// The variables picker of step 2 (VarTable in app.py): NiceGUI's table.js with its own search box and the list of
// chosen variables, so it can be worked from the keyboard without waiting for the server.
//
// Search box: ↑/↓ (PageUp/PageDown) move a highlight through the matching rows, across pages; Enter ticks or unticks
// the highlighted row (the first match while typing) and selects the typed words, so the next search replaces them;
// Esc clears the search; Backspace in an empty box goes to the chosen list.
// Chosen list: one chip per ticked variable. ←/→ (Home/End) move, Delete/Backspace/Enter/Space untick, Esc or typing
// goes back to the search. A click on a chip unticks it too.
//
// Ticks are sent as the table's own "selection" event, and shown at once (pending) until the server echoes them.
// as in search_select.js: ignore case, accents and punctuation
const fold = (s) =>
  String(s ?? "")
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLocaleLowerCase()
    .replace(/[^\p{L}\p{N}]+/gu, " ")
    .trim();
const SR_ONLY = "position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap";

export default {
  inheritAttrs: false,
  props: {
    columns: Array,
    rows: Array,
    rowKey: { type: String, default: "id" },
    selected: Array,
    filter: String, // NiceGUI's filter prop: the search lives here instead, so it is kept off the table
  },
  template: `
    <div class="column no-wrap w-full" style="gap:8px">
      <div class="row items-center justify-between w-full" style="gap:8px">
        <q-input ref="search" v-model="query" dense outlined clearable placeholder="Search variables…"
                 class="w-80" aria-label="Search variables" :aria-describedby="hintId" @keydown="onSearchKey">
          <template #prepend><q-icon name="search" /></template>
        </q-input>
        <span class="edh-muted text-caption">{{ chosen.length ? chosen.length + " selected" : "none selected" }}</span>
      </div>
      <div :id="hintId" class="edh-muted text-caption">
        <kbd>↑</kbd><kbd>↓</kbd> pick a row · <kbd>Enter</kbd> tick / untick · <kbd>Esc</kbd> clear the search ·
        <kbd>Backspace</kbd> on an empty search goes to the chosen list, where <kbd>Delete</kbd> unticks
      </div>
      <div class="row items-center w-full edh-sel-box" role="group" aria-label="Chosen variables"
           style="gap:6px 8px;position:sticky;top:64px;z-index:var(--z-sticky);padding:8px 12px">
        <span class="text-weight-medium q-mr-xs">Selected</span>
        <span v-if="!chosen.length" class="edh-muted">none, tick variables below</span>
        <template v-for="g in groups" :key="g.id">
          <span v-if="many" class="edh-muted text-caption q-ml-sm">{{ g.title }}:</span>
          <q-chip v-for="c in g.items" :key="c.key" dense square clickable icon-right="close"
                  class="edh-sel-chip edh-mono q-ma-none" :tabindex="c.i === chipFocus ? 0 : -1"
                  :aria-label="'Untick ' + c.row.name" @click="untick(c.i)" @keydown="onChipKey($event, c.i)"
                  @focus="chipFocus = c.i">{{ c.row.name }}</q-chip>
        </template>
      </div>
      <span aria-live="polite" style="${SR_ONLY}">{{ announce }}</span>
      <q-table ref="qRef" v-bind="$attrs" :columns="columns" :rows="rows" :row-key="rowKey"
               :selected="shownSelected" :filter="query || ''" :filter-method="filterRows"
               :table-row-class-fn="rowClass">
        <template v-for="(_, slot) in $slots" v-slot:[slot]="slotProps">
          <slot :name="slot" v-bind="slotProps || {}" />
        </template>
      </q-table>
    </div>
  `,
  data() {
    return {
      query: "",
      active: null, // key of the highlighted row
      pending: {}, // key -> {row, added}: ticks sent and not yet echoed by the server
      chipFocus: 0,
      announce: "",
      hintId: `edh-var-hint-${Math.random().toString(36).slice(2, 8)}`,
    };
  },
  computed: {
    selectedKeys() {
      return new Set((this.selected || []).map((r) => this.key(r)));
    },
    shownSelected() {
      const out = (this.selected || []).filter((r) => this.pending[this.key(r)]?.added !== false);
      for (const [k, p] of Object.entries(this.pending)) if (p.added && !this.selectedKeys.has(k)) out.push(p.row);
      return out;
    },
    many() {
      return new Set((this.rows || []).map((r) => r.ds_id)).size > 1;
    },
    // the ticked rows in table order, grouped by dataset; each with its index in the flat list (the chip order)
    groups() {
      const shown = new Set(this.shownSelected.map((r) => this.key(r)));
      const byDs = new Map();
      for (const r of this.rows || []) {
        if (!shown.has(this.key(r))) continue;
        if (!byDs.has(r.ds_id)) byDs.set(r.ds_id, { id: r.ds_id ?? "", title: r.dataset, items: [] });
        byDs.get(r.ds_id).items.push({ key: this.key(r), row: r });
      }
      let i = 0;
      const groups = [...byDs.values()];
      for (const g of groups) for (const c of g.items) c.i = i++;
      return groups;
    },
    chosen() {
      return this.groups.flatMap((g) => g.items);
    },
  },
  watch: {
    selected() {
      // forget the pending ticks the server now agrees with
      const keep = {};
      for (const [k, p] of Object.entries(this.pending)) if (p.added !== this.selectedKeys.has(k)) keep[k] = p;
      this.pending = keep;
    },
    query() {
      this.active = null;
      this.$nextTick(() => {
        if (this.query) this.active = this.matches()[0] ? this.key(this.matches()[0]) : null;
      });
    },
    rows() {
      if (this.active != null && !(this.rows || []).some((r) => this.key(r) === this.active)) this.active = null;
    },
  },
  methods: {
    key(row) {
      return row?.[this.rowKey];
    },
    matches() {
      return this.$refs.qRef?.filteredSortedRows || [];
    },
    isTicked(k) {
      return this.pending[k] ? this.pending[k].added : this.selectedKeys.has(k);
    },
    // every word must appear in the name, description, units or dataset, in any order. The best matches come
    // first, so Enter ticks what was typed: the exact name, then names that start with it, names that hold every
    // word, and last the rows that match on their description only
    filterRows(rows, terms) {
      const words = fold(terms).split(" ").filter(Boolean);
      if (!words.length) return rows;
      const q = words.join(" ");
      const found = [];
      rows.forEach((r, i) => {
        const name = fold(r.name);
        const all = `${name} ${fold(r.long_name)} ${fold(r.units)} ${fold(r.dataset)} ${fold(r.ds_id)}`;
        if (!words.every((w) => all.includes(w))) return;
        const rank = name === q ? 0 : name.startsWith(q) ? 1 : words.every((w) => name.includes(w)) ? 2 : 3;
        found.push([rank, i, r]);
      });
      return found.sort((a, b) => a[0] - b[0] || a[1] - b[1]).map((x) => x[2]);
    },
    rowClass(row) {
      return this.key(row) === this.active ? "edh-row-active" : "";
    },
    setTicked(row, added) {
      const k = this.key(row);
      this.pending = { ...this.pending, [k]: { row, added } };
      this.$emit("selection", { rows: [row], keys: [k], added });
      this.$nextTick(() => {
        this.announce = `${row.name} ${added ? "ticked" : "unticked"}, ${this.chosen.length} selected`;
      });
    },
    // the highlight: move it by delta rows among the matches and turn to its page
    move(delta) {
      const rows = this.matches();
      if (!rows.length) return;
      let i = rows.findIndex((r) => this.key(r) === this.active);
      i = i < 0 ? (delta > 0 ? 0 : rows.length - 1) : Math.min(rows.length - 1, Math.max(0, i + delta));
      this.active = this.key(rows[i]);
      const q = this.$refs.qRef;
      const per = this.$attrs.pagination?.rowsPerPage || 0;
      if (per && !q.computedRows.some((r) => this.key(r) === this.active)) {
        q.setPagination({ page: Math.floor(i / per) + 1 });
      }
      const row = rows[i];
      this.announce = `${row.name}${row.long_name ? ", " + row.long_name : ""}, ${this.isTicked(this.active) ? "ticked" : "not ticked"}`;
    },
    toggleActive() {
      const rows = this.matches();
      let row = rows.find((r) => this.key(r) === this.active);
      if (!row) {
        if (!rows.length) {
          this.announce = "No variable matches these words.";
          return;
        }
        row = rows[0];
        this.active = this.key(row);
      }
      this.setTicked(row, !this.isTicked(this.active));
    },
    onSearchKey(e) {
      const per = this.$attrs.pagination?.rowsPerPage || 8;
      const steps = { ArrowDown: 1, ArrowUp: -1, PageDown: per, PageUp: -per };
      if (e.key in steps) {
        e.preventDefault();
        this.move(steps[e.key]);
      } else if (e.key === "Enter") {
        e.preventDefault();
        this.toggleActive();
        e.target.select?.();
      } else if (e.key === "Escape" && this.query) {
        e.preventDefault();
        e.stopPropagation();
        this.query = "";
      } else if (e.key === "Backspace" && !e.target.value && this.chosen.length) {
        e.preventDefault();
        this.focusChip(this.chosen.length - 1);
      }
    },
    focusChip(i) {
      this.chipFocus = i;
      this.$nextTick(() => this.$el.querySelectorAll(".edh-sel-chip")[i]?.focus());
    },
    focusSearch() {
      this.$refs.search?.focus();
      this.$nextTick(() => {
        const input = this.$refs.search?.$el.querySelector("input");
        input?.setSelectionRange(input.value.length, input.value.length);
      });
    },
    untick(i) {
      const c = this.chosen[i];
      if (!c) return;
      const hadFocus = this.$el.contains(document.activeElement) && document.activeElement.closest(".edh-sel-chip");
      this.setTicked(c.row, false);
      if (!hadFocus) return;
      this.$nextTick(() => (this.chosen.length ? this.focusChip(Math.min(i, this.chosen.length - 1)) : this.focusSearch()));
    },
    onChipKey(e, i) {
      const last = this.chosen.length - 1;
      const to = { ArrowRight: i + 1, ArrowDown: i + 1, ArrowLeft: i - 1, ArrowUp: i - 1, Home: 0, End: last }[e.key];
      if (to !== undefined) {
        e.preventDefault();
        this.focusChip(Math.min(last, Math.max(0, to)));
      } else if (e.key === "Delete" || e.key === "Backspace") {
        e.preventDefault();
        this.untick(i);
      } else if (e.key === " ") {
        e.preventDefault(); // the chip unticks on keyup; keep the page from scrolling
      } else if (e.key === "Escape") {
        e.preventDefault();
        this.focusSearch();
      } else if (e.key.length === 1 && e.key !== " " && !e.ctrlKey && !e.metaKey && !e.altKey) {
        e.preventDefault(); // typing starts a new search
        this.query = e.key;
        this.focusSearch();
      }
    },
  },
};
