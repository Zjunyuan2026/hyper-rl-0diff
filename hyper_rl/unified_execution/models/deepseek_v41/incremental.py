# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Per-step request boundaries for flattened DS4.1 projection, compression and Engram."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PairRows:
    """HP compressor block plan indexing [live projections, pending projections]."""

    rows: torch.Tensor
    ratio: int = 2

    def indices(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Return both rows of each complete pair and the row supplying its rotary coefficients."""
        rows = self.rows.to(device)
        return rows, rows[::2]


class QueryBatch:
    """An eager scheduler step, in query_start_loc order, with request-local key positions."""

    def __init__(self, offsets: torch.Tensor, lengths: torch.Tensor, positions: torch.Tensor, capacity: int) -> None:
        if offsets.device.type != "cpu" or lengths.device.type != "cpu":
            raise ValueError("Expected scheduler CPU lengths and query boundaries")
        self.count = lengths.numel()
        if not self.count or offsets.shape != (self.count + 1,) or offsets[0] != 0:
            raise ValueError("Invalid DS4.1 query offsets")
        sizes = offsets.diff().long()
        starts = lengths.long() - sizes
        if (sizes <= 0).any() or (starts < 0).any() or (lengths > capacity).any():
            raise ValueError("Invalid scheduled DS4.1 request")
        self.size = int(offsets[-1])
        if positions.shape != (self.size,):
            raise ValueError("DS4.1 positions must cover the live query rows")
        self.max_length = int(lengths.max())
        self.max_query = int(sizes.max())
        self.has_history = bool(starts.any())
        self.positions = positions
        self.starts = starts
        self.offsets = offsets
        self.lengths = lengths

        # Build the routing indices once from CPU scheduler metadata. No per-layer nonzero or device sync.
        cpu = torch.device("cpu")
        device = positions.device
        requests = torch.arange(self.count, device=cpu).repeat_interleave(sizes)
        rows = torch.arange(self.size, device=cpu)
        absolute = rows + (starts - offsets[:-1])[requests]
        finish = rows[absolute % 2 == 1]
        owner = requests[finish]
        first = torch.where(finish == offsets[owner], self.size + owner, finish - 1)
        self.pairs = PairRows(torch.stack((first, finish), dim=1).flatten().to(device))
        self.requests = requests.to(device)
        self.pending = (lengths % 2 == 1).nonzero().flatten().to(device)
        self.last = (offsets[1:].long() - 1).to(device)
        self.needs_previous = bool((starts % 2).any())
        self._routes = {}

    def engram(self, pages: torch.Tensor, table: torch.Tensor, ids: torch.Tensor,
               depth: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Publish live IDs and return one masked history window per token, isolated by physical page."""
        width = pages.size(1)
        shifts = torch.arange(depth, -1, -1, device=ids.device)
        positions = self.positions[:, None] - shifts
        safe = positions.clamp_min(0)
        blocks = table[self.requests[:, None], safe // width].long()
        slots = blocks * width + safe % width
        flat = pages.view(-1)
        flat.index_copy_(0, slots[:, -1].contiguous(), ids.to(flat.dtype))
        tokens = flat.index_select(0, slots.flatten()).view_as(slots).long()
        return tokens, positions >= 0

    def _index_route(self, ratio: int, topk: int, page_size: int):
        """Map the ragged suffixes to HP's rectangular batch once per scheduler step."""
        device = self.positions.device
        cpu = torch.device("cpu")
        first = self.starts.clamp_min((topk + 1) * ratio - 1)
        active = (self.lengths > first).nonzero().flatten()
        counts = self.lengths[active] - first[active]
        width = int(counts.max())
        columns = torch.arange(width, device=cpu)
        source = (columns < counts[:, None]).flatten().nonzero().flatten()
        offset = columns.minimum(counts[:, None] - 1)
        rows = (self.offsets[active + 1] - counts)[:, None] + offset
        target = rows.flatten().index_select(0, source)
        upper = (first[active, None] + offset + 1) // ratio
        blocks = (self.max_length // ratio + page_size - 1) // page_size
        padding = torch.arange(blocks, device=cpu) * page_size >= (self.lengths[active, None] // ratio)
        return tuple(t.to(device) for t in (active, padding, rows, upper, source, target))

    def index_select(self, select, pages: torch.Tensor, table: torch.Tensor, query: torch.Tensor,
                     weights: torch.Tensor, ratio: int, topk: int) -> torch.Tensor:
        """Run the HP fixed-width indexer only on suffix rows with more than TopK visible keys."""
        key = (ratio, topk, pages.size(1))
        if key not in self._routes:
            self._routes[key] = self._index_route(*key)
        active, padding, rows, upper, source, target = self._routes[key]
        blocks = table.index_select(0, active)[:, :padding.size(1)]
        indices = blocks.masked_fill(padding, 0).flatten().long()
        keys = pages.index_select(0, indices).reshape(active.numel(), -1, pages.size(-1))
        keys = keys[:, :self.max_length // ratio]
        q = query[0].index_select(0, rows.flatten()).unflatten(0, rows.shape)
        w = weights[0].index_select(0, rows.flatten()).unflatten(0, rows.shape)
        selected, _ = select(q, keys, w, None, 0, None, None, None, upper)
        rank = torch.arange(topk, device=query.device, dtype=torch.int32)
        visible = (self.positions.int()[:, None] + 1) // ratio
        result = torch.where(rank < visible, rank, -1)
        result.index_copy_(0, target, selected.flatten(0, 1).index_select(0, source))
        return result.unsqueeze(0)


class DecodeBatch:
    """One query per request in a vLLM FULL bucket, including inactive rows.

    Capacity bounds metadata shapes only. The paged kernels use live device
    lengths and block tables, so no dense max-context key bank is materialized.
    """

    max_query = 1
    needs_previous = True

    def __init__(self, lengths: torch.Tensor, positions: torch.Tensor, capacity: int,
                 *, swa_slots: torch.Tensor | None = None) -> None:
        self.count = self.size = positions.numel()
        if lengths.shape != positions.shape or positions.ndim != 1 or not self.size:
            raise ValueError("Decode requires one device length per query")
        if swa_slots is not None:
            # The DP dummy has a synthetic length but no scheduler-owned slots.
            # SWA owns every real token, including an incomplete C2 pair.
            if swa_slots.shape != lengths.shape:
                raise ValueError("Decode requires one SWA slot per query")
            lengths = torch.where(swa_slots >= 0, lengths, 0)
        self.positions = positions
        self.lengths = lengths
        self.max_length = capacity
        self.live = lengths > 0
        self.pending_mask = (lengths % 2 == 1).view(-1, 1, 1, 1)
        self.requests = torch.arange(self.count, device=positions.device)
        # HP appends the previous C2 row after all current rows. vLLM supplies
        # skipped (-1) cache slots for pairs which have not completed yet.
        self.pairs = PairRows(torch.stack((self.requests + self.size, self.requests), dim=1).flatten())

    def engram(self, pages: torch.Tensor, table: torch.Tensor, ids: torch.Tensor,
               depth: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Update only live history. Never follow stale page IDs from bucket padding."""
        width = pages.size(1)
        positions = torch.where(self.live, self.positions, 0)[:, None] - torch.arange(
            depth, -1, -1, device=ids.device,
        )
        safe = positions.clamp_min(0)
        blocks = table[self.requests[:, None], safe // width]
        slots = torch.where(self.live[:, None], blocks, 0).long() * width + safe % width
        flat = pages.view(-1)
        dest = slots[:, -1].contiguous()
        # Block zero is reserved by vLLM. Padded writes preserve its contents.
        flat.index_copy_(0, dest, torch.where(self.live, ids.to(flat.dtype), flat.index_select(0, dest)))
        tokens = flat.index_select(0, slots.flatten()).view_as(slots).long()
        return tokens, (positions >= 0) & self.live[:, None]


class PairState:
    """Read and commit the private ring rows used by an HP C2 source layer."""

    def __init__(self, batch: QueryBatch | DecodeBatch, state: torch.Tensor, slots: torch.Tensor) -> None:
        self.batch = batch
        self.state = state
        self.slots = slots
        self.previous = state.index_select(0, slots) if batch.needs_previous else None
        self.rotary = ()

    def _append_previous(self, values: torch.Tensor, column: int) -> torch.Tensor:
        if self.previous is None:
            return values
        saved = self.previous[:, column, 0, :values.size(-1)]
        return torch.cat((values, saved[None].to(values.dtype)), dim=1)

    def embeddings(self, embeddings: tuple) -> tuple:
        """Use the first token of each completed pair, including pairs spanning two steps."""
        self.rotary = embeddings
        first = self.batch.pairs.rows[::2].contiguous()
        return tuple(self._append_previous(values, i).index_select(1, first)
                     for i, values in enumerate(embeddings, 1))

    def projections(self, projected: torch.Tensor) -> torch.Tensor:
        """Save only unfinished projections. HP handles the actual pooling and normalization."""
        result = self._append_previous(projected, 0)
        if isinstance(self.batch, DecodeBatch):
            updates = torch.zeros_like(self.previous)
            for column, values in enumerate((projected, *self.rotary)):
                updates[:, column, 0, :values.size(-1)].copy_(values[0])
            self.state.index_copy_(0, self.slots, torch.where(self.batch.pending_mask, updates, self.previous))
            return result
        pending = self.batch.pending
        if pending.numel():
            slots = self.slots.index_select(0, pending)
            last = self.batch.last.index_select(0, pending)
            updates = self.state.new_zeros((pending.numel(), *self.state.shape[1:]))
            for column, values in enumerate((projected, *self.rotary)):
                updates[:, column, 0, :values.size(-1)].copy_(values[0].index_select(0, last))
            self.state.index_copy_(0, slots, updates)
        return result
