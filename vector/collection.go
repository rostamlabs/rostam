// SPDX-License-Identifier: Apache-2.0

package vector

import (
	"fmt"
	"io"
	"sync"
	"sync/atomic"
	"time"
)

// Collection is a named vector index. It wraps a VectorIndex implementation
// with a name and exposes the same VectorIndex API so callers can hold one
// handle per logical collection. CollectionStore manages the registry of these.
// The concrete index (HNSW today; IVF-Flat in future) is chosen at construction
// time and addressed only through the VectorIndex interface thereafter.
type Collection struct {
	name string
	cfg  Config
	idx  VectorIndex

	// Write-ahead log (nil unless Config.WAL). opMu serializes {apply + WAL
	// append} against {checkpoint + WAL rotate} so a Flush never truncates an op
	// it didn't capture. Only taken when wal != nil (zero overhead otherwise).
	wal  *wal
	opMu sync.Mutex

	// sweeper lifecycle
	sweepStop  chan struct{}
	sweepDone  chan struct{}
	sweepStart sync.Once

	// inuse counts in-flight operations holding this collection (taken by
	// CollectionStore.Acquire, dropped by Release). retire() drains it to zero
	// before unmapping, so a concurrent RestoreAll/Drop never munmaps mmap-backed
	// storage under an in-flight reader (a fatal SIGBUS; benign-but-guarded for
	// heap collections).
	inuse atomic.Int64
	// pins counts every pin taken through the store (Acquire), never
	// decremented. An eviction compares it before and after its upload: a
	// change means the collection was used in between, so the snapshot it
	// uploaded may be missing a write, and it stays resident (see
	// CollectionStore.EvictCollection).
	pins atomic.Uint64

	// readOnly, when non-nil, is why this collection refuses every change: its
	// files are kept exactly as they are, and every mutator, flush and
	// checkpoint returns it (wrapping ErrCollectionReadOnly). Set once before
	// the collection is published, never cleared; nil for every ordinary
	// collection.
	readOnly error

	// lastAccess is the injected-clock unix-nanos timestamp of the most recent
	// resolve (CollectionStore.Acquire) or promote, driving the idle cold-tier
	// sweeper (CollectionStore.SweepCold). 0 = never stamped (a fresh/never-resolved
	// collection), which the sweeper treats as first-sight. Stored lock-free from
	// the read-locked Acquire hot path and read by the write-locked sweeper, so it
	// must be atomic — the per-collection atomic keeps the shared last-access map
	// off the hot path entirely.
	lastAccess atomic.Int64

	// Bulk-load staging: StageBulk accumulates (id, vec) pairs cheaply (concurrent
	// appends under stageMu); BuildStaged then builds the whole set into the empty
	// index in one concurrent pass (hnsw.BuildConcurrent — multi-core). This is
	// the fast initial-load path: serialized single inserts can't parallelize the
	// HNSW build, but a staged bulk build can. Only valid on an empty index.
	stageMu   sync.Mutex
	stageIDs  []uint64
	stageVecs [][]float32
	// stageMetas is the OPTIONAL payload column of the staging buffer, and it is
	// LAZY: nil for as long as every staged batch has been vectors-only, so the
	// vector-only load pays nothing (not even one nil map per point — at 1M points
	// that column alone is 8 MB). The first payload-bearing batch backfills nils
	// for everything already staged and from then on the column is kept exactly
	// len(stageIDs) long. Keeping it dense once it exists is what lets a mixed
	// load — some batches with payloads, some without — stay aligned; a sparse or
	// per-batch representation would put point i's payload on point j.
	stageMetas []Metadata
}

// NewCollection constructs a Collection backed by an in-memory index. The
// concrete implementation is selected by newIndex (HNSW today; a future
// IndexType switch can pick IVF-Flat). Returns the same config-validation
// errors as the chosen implementation.
func NewCollection(name string, cfg Config) (*Collection, error) {
	cfg = applyHNSWDefaults(cfg)
	idx, err := newIndex(cfg)
	if err != nil {
		return nil, err
	}
	return &Collection{name: name, cfg: cfg, idx: idx}, nil
}

// applyHNSWDefaults fills the standard graph parameters when a caller leaves
// them zero, so an HNSW collection built from just Dim and Metric works —
// matching the "default 16" the Config.M comment has always promised, and the
// defaults the HTTP and Python layers already apply before the engine sees the
// config. Previously only those outer layers defaulted and the engine rejected
// zero, so the same create succeeded over the wire and failed from the Go
// library. Vamana resolves its own geometry in applyVamanaDefaults; IVF requires
// its parameters and validates them, so both are left untouched — only the
// zero-value (HNSW) IndexType is filled here. Non-positive is treated as unset,
// matching the HTTP layer, so a negative value still becomes the default rather
// than a surprise ErrInvalidM.
func applyHNSWDefaults(cfg Config) Config {
	if cfg.IndexType != IndexHNSW {
		return cfg
	}
	if cfg.M <= 0 {
		cfg.M = 16
	}
	if cfg.EfConstruction <= 0 {
		cfg.EfConstruction = 200
	}
	if cfg.EfSearch <= 0 {
		cfg.EfSearch = 64
	}
	return cfg
}

// newIndex builds the in-memory VectorIndex implementation for cfg, dispatching
// on cfg.IndexType. IndexHNSW (the zero value) builds the graph index; IndexIVF
// builds an IVF-Flat index. This is the single construction dispatch point — both
// returned types satisfy VectorIndex.
func newIndex(cfg Config) (VectorIndex, error) {
	switch cfg.IndexType {
	case IndexIVF:
		return newIVF(cfg)
	case IndexVamana:
		return newVamana(cfg)
	case IndexGPU:
		return newGPUIndex(cfg)
	default:
		return newHNSW(cfg)
	}
}

// openIndex reopens the VectorIndex implementation for cfg, dispatching on
// cfg.IndexType. IndexHNSW reopens its persistent (mmap-backed) sidecar via
// openPersist. A Persistent IndexIVF reopens its instant-restart mmap sidecar via
// openPersistIVF (re-maps the vecs file, reads the .meta sidecar — no full float
// re-read); a non-persistent IndexIVF is snapshot-only, so openIVF returns a fresh
// empty index the caller then Restores. Mirrors newIndex as the single reopen
// dispatch point.
func openIndex(cfg Config, metaPath string) (VectorIndex, error) {
	switch cfg.IndexType {
	case IndexIVF:
		if cfg.Persistent {
			return openPersistIVF(cfg, metaPath)
		}
		return openIVF(cfg, metaPath)
	case IndexVamana:
		// A Persistent Vamana instant-restarts via the single-layer hnsw sidecar
		// (SavePersist / openPersist): the level-0 slab (stride VamanaR) lives in the
		// GraphMmapPath, the float vectors in the MmapPath, and the ids + medoid entry
		// point in the .meta sidecar. newPersistShell re-pins the single-layer geometry
		// (mL=0, m0=VamanaR, vamana=true, pruneAlpha) from cfg. A non-persistent Vamana
		// is snapshot-only: openVamana returns a fresh empty index the caller Restores.
		if cfg.Persistent {
			return openPersist(cfg, metaPath)
		}
		return openVamana(cfg, metaPath)
	case IndexGPU:
		return openGPUIndex(cfg, metaPath)
	default:
		return openPersist(cfg, metaPath)
	}
}

// openPersistentCollection reopens a persistent (mmap-backed) collection by
// mapping its files — instant restart, no graph rebuild — instead of the
// snapshot replay NewCollection+Restore does. cfg must carry the store-managed
// QuantStorage/MmapPath/GraphMmapPath (see CollectionStore.effectiveConfig).
func openPersistentCollection(name string, cfg Config, metaPath string) (*Collection, error) {
	idx, err := openIndex(cfg, metaPath)
	if err != nil {
		return nil, err
	}
	return &Collection{name: name, cfg: cfg, idx: idx}, nil
}

// refuseReadOnly returns the collection's read-only error, nil when it accepts
// changes. Every mutator calls it first.
func (c *Collection) refuseReadOnly() error { return c.readOnly }

// ReadOnly returns why the collection refuses changes, or nil when it accepts
// them.
func (c *Collection) ReadOnly() error { return c.readOnly }

// Name returns the collection name.
func (c *Collection) Name() string { return c.name }

// Config returns the collection's configuration (immutable after construction).
func (c *Collection) Config() Config { return c.cfg }

// Release drops a reference taken by CollectionStore.Acquire. Pair every Acquire
// with exactly one Release (typically via defer).
func (c *Collection) Release() { c.inuse.Add(-1) }

// retire waits for in-flight users (Acquire holders) to drain, then stops the
// sweeper, closes the index (unmapping any mmap files), and runs cleanup (e.g.
// deleting this generation's mmap files). It must be called only AFTER the
// collection has been removed from the store map, so no new Acquire can observe
// it; existing holders finish first. The brief spin is fine — retire is a
// structural-change path (RestoreAll / Drop), not the hot path.
func (c *Collection) retire(cleanup func()) {
	for c.inuse.Load() > 0 {
		time.Sleep(200 * time.Microsecond)
	}
	c.Stop()
	_ = c.Close()
	if cleanup != nil {
		cleanup()
	}
}

// Insert delegates to the underlying index with the given TTL (0 = no expiry),
// metadata (nil = none), and sparse vector (nil = none). It starts the
// background sweeper on the first call.
func (c *Collection) Insert(id uint64, vec []float32, ttl time.Duration, meta Metadata, sparse *SparseVector) error {
	_, err := c.InsertCAS(id, vec, ttl, meta, sparse, CASCond{})
	return err
}

// InsertKeyTTL is Insert carrying an OPTIONAL per-key payload TTL map (key ->
// RELATIVE ms); the engine computes the absolute deadline now+ttl at insert and
// the WAL logs the resulting absolute map (so replay restores it verbatim).
// Empty/nil keyTTLMs behaves exactly like Insert (zero-overhead).
func (c *Collection) InsertKeyTTL(id uint64, vec []float32, ttl time.Duration, meta Metadata, sparse *SparseVector, keyTTLMs map[string]int64) error {
	_, err := c.InsertCASKeyTTL(id, vec, ttl, meta, sparse, keyTTLMs, CASCond{})
	return err
}

// InsertCAS is Insert with an optimistic-CAS precondition (CASCond{} = no
// precondition, an unconditional write that still bumps the version). It returns
// the resulting version on success; on a CAS mismatch it returns
// ErrVersionConflict with no mutation (and nothing WAL-logged). The check+bump and
// the WAL append are serialized under opMu so engine + WAL agree.
func (c *Collection) InsertCAS(id uint64, vec []float32, ttl time.Duration, meta Metadata, sparse *SparseVector, cas CASCond) (uint64, error) {
	return c.InsertCASKeyTTL(id, vec, ttl, meta, sparse, nil, cas)
}

// InsertCASKeyTTL is InsertCAS carrying an OPTIONAL per-key payload TTL map (key
// -> RELATIVE ms). The engine computes the resulting ABSOLUTE deadline map and
// returns it, so the WAL logs the absolute deadlines (replay restores them
// verbatim, time-stable). Empty/nil keyTTLMs is the zero-overhead path
// (byte-identical WAL record).
func (c *Collection) InsertCASKeyTTL(id uint64, vec []float32, ttl time.Duration, meta Metadata, sparse *SparseVector, keyTTLMs map[string]int64, cas CASCond) (uint64, error) {
	if err := c.refuseReadOnly(); err != nil {
		return 0, err
	}
	c.startSweeper()
	if c.wal == nil {
		version, _, err := c.idx.Insert(id, vec, ttl, meta, sparse, keyTTLMs, cas)
		return version, err
	}
	// Apply, then log on success (an op is durable iff its fsync'd WAL record
	// exists; a crash before the append loses an un-acked op — consistent). The
	// resulting version AND the resulting absolute per-key deadlines are logged so
	// replay restores them verbatim.
	//
	// opMu is held across {apply + WAL WRITE} only (preserving apply order and the
	// log's byte order), scoped to a closure so a panic inside idx.Insert or the
	// WAL append still unlocks opMu via the deferred Unlock instead of leaking it
	// forever — server/handlers.go recovers per-request panics (crafted frames can
	// panic in arg decoders / index code), so an unrecovered lock would silently
	// deadlock every later write on this collection. The closure returns before
	// the durability wait so concurrent writers overlap in commitWaitStaged and
	// the leader-fsync actually batches them (the group-commit machinery in wal.go
	// otherwise degenerates to one fsync per op).
	version, seq, err := func() (uint64, uint64, error) {
		c.opMu.Lock()
		defer c.opMu.Unlock()
		if err := c.wal.refuseWrite(); err != nil {
			return 0, 0, err
		}
		version, keyExpires, err := c.idx.Insert(id, vec, ttl, meta, sparse, keyTTLMs, cas)
		if err != nil {
			return 0, 0, err
		}
		seq, err := c.wal.appendInsertStaged(id, vec, ttl, meta, sparse, keyExpires, version)
		return version, seq, err
	}()
	if err != nil {
		return 0, err
	}
	if err := c.wal.commitWaitStaged(seq); err != nil {
		return 0, err
	}
	return version, nil
}

// InsertCASKeyTTLAt is InsertCASKeyTTL whose point/per-key TTL deadlines and CAS
// liveness are stamped against the EXPLICIT leader clock nowMs (unix millis)
// instead of the wall clock — the replicated-apply variant the vector op handler
// uses under an apply stamp so every replica computes byte-identical absolute
// deadlines (#4 vector TTL determinism, mirroring cache.PutAt via TxContext.Put).
// The WAL (single-node only; off under cluster replication) still logs the
// resulting ABSOLUTE deadlines verbatim.
func (c *Collection) InsertCASKeyTTLAt(id uint64, vec []float32, ttl time.Duration, meta Metadata, sparse *SparseVector, keyTTLMs map[string]int64, cas CASCond, nowMs int64) (uint64, error) {
	if err := c.refuseReadOnly(); err != nil {
		return 0, err
	}
	c.startSweeper()
	if c.wal == nil {
		version, _, err := c.idx.InsertAt(id, vec, ttl, meta, sparse, keyTTLMs, cas, nowMs)
		return version, err
	}
	// opMu is held across {apply + WAL WRITE} only, scoped to a closure (see
	// InsertCASKeyTTL) so a panic inside idx.InsertAt or the WAL append still
	// unlocks opMu via the deferred Unlock instead of leaking it forever, then
	// released BEFORE the durability wait so concurrent writers overlap in
	// commitWaitStaged and the leader-fsync actually batches them. ops/builtin.go
	// routes every replicated-apply insert through this path (tx.applyStamped); it
	// only reaches the WAL branch below on a collection actually configured with
	// one (c.wal != nil) — a no-op skip otherwise, unchanged from before.
	version, seq, err := func() (uint64, uint64, error) {
		c.opMu.Lock()
		defer c.opMu.Unlock()
		if err := c.wal.refuseWrite(); err != nil {
			return 0, 0, err
		}
		version, keyExpires, err := c.idx.InsertAt(id, vec, ttl, meta, sparse, keyTTLMs, cas, nowMs)
		if err != nil {
			return 0, 0, err
		}
		seq, err := c.wal.appendInsertStaged(id, vec, ttl, meta, sparse, keyExpires, version)
		return version, seq, err
	}()
	if err != nil {
		return 0, err
	}
	if err := c.wal.commitWaitStaged(seq); err != nil {
		return 0, err
	}
	return version, nil
}

// RestoreInsert inserts id with an EXACT per-point version set verbatim (NOT
// bumped) — the version-preserving primitive used by WAL replay and the
// reshard/resplit backfill so a copied point keeps its version. keyExpires is the
// ABSOLUTE per-key payload deadline map restored VERBATIM (NOT recomputed now+ttl)
// — replay logs and restores it time-stable; the reshard copy pass passes nil
// today (a follow-up could carry the copied point's key deadlines). WAL-logs the
// insert with that version + keyExpires so a later replay restores them too. Starts
// the sweeper like Insert.
func (c *Collection) RestoreInsert(id uint64, vec []float32, ttl time.Duration, meta Metadata, sparse *SparseVector, keyExpires map[string]uint64, version uint64) error {
	if err := c.refuseReadOnly(); err != nil {
		return err
	}
	// Checked HERE as well as in the engine body, because THIS layer owns the
	// {apply, then append} ordering below: idx.RestoreInsert mutates the index
	// before the WAL append runs, so a payload the codec cannot encode has to be
	// refused before either step, not between them.
	if err := checkRecordValues(meta); err != nil {
		return err
	}
	c.startSweeper()
	if c.wal == nil {
		return c.idx.RestoreInsert(id, vec, ttl, meta, sparse, keyExpires, version)
	}
	// opMu is held across {apply + WAL WRITE} only, scoped to a closure so a panic
	// still unlocks it (see InsertCASKeyTTL), then released BEFORE the durability
	// wait. A restore/reshard backfill is a HIGH-VOLUME writer: holding opMu across
	// the fsync would make it the permanent fsync leader and serialize every
	// concurrent live writer behind it, exactly the group-commit collapse the
	// staged pattern exists to avoid.
	seq, err := func() (uint64, error) {
		c.opMu.Lock()
		defer c.opMu.Unlock()
		if err := c.wal.refuseWrite(); err != nil {
			return 0, err
		}
		if err := c.idx.RestoreInsert(id, vec, ttl, meta, sparse, keyExpires, version); err != nil {
			return 0, err
		}
		return c.wal.appendInsertStaged(id, vec, ttl, meta, sparse, keyExpires, version)
	}()
	if err != nil {
		return err
	}
	return c.wal.commitWaitStaged(seq)
}

// RestoreInsertAt is RestoreInsert stamping the POINT ttl deadline against the
// EXPLICIT leader clock nowMs (keyExpires installed VERBATIM) — the replicated
// version-preserving insert path (reshard/resplit backfill) under an apply stamp
// (#4 vector TTL determinism).
func (c *Collection) RestoreInsertAt(id uint64, vec []float32, ttl time.Duration, meta Metadata, sparse *SparseVector, keyExpires map[string]uint64, version uint64, nowMs int64) error {
	if err := c.refuseReadOnly(); err != nil {
		return err
	}
	// See RestoreInsert: this layer applies before it appends.
	if err := checkRecordValues(meta); err != nil {
		return err
	}
	c.startSweeper()
	if c.wal == nil {
		return c.idx.RestoreInsertAt(id, vec, ttl, meta, sparse, keyExpires, version, nowMs)
	}
	// Staged commit (see RestoreInsert): opMu across {apply + WAL WRITE} only.
	seq, err := func() (uint64, error) {
		c.opMu.Lock()
		defer c.opMu.Unlock()
		if err := c.wal.refuseWrite(); err != nil {
			return 0, err
		}
		if err := c.idx.RestoreInsertAt(id, vec, ttl, meta, sparse, keyExpires, version, nowMs); err != nil {
			return 0, err
		}
		return c.wal.appendInsertStaged(id, vec, ttl, meta, sparse, keyExpires, version)
	}()
	if err != nil {
		return err
	}
	return c.wal.commitWaitStaged(seq)
}

// InsertIfAbsent delegates to the underlying index's atomic insert-if-absent
// (no-op returning inserted=false when id is already live). On a real insert
// with a WAL configured the op is logged as a plain insert (replay is idempotent
// and if-absent collapses to the same stored state). Starts the sweeper like Insert.
func (c *Collection) InsertIfAbsent(id uint64, vec []float32, ttl time.Duration, meta Metadata, sparse *SparseVector) (bool, error) {
	return c.InsertIfAbsentVersion(id, vec, ttl, meta, sparse, nil, 0)
}

// InsertIfAbsentVersion is InsertIfAbsent that, on a real insert, sets the
// point's version VERBATIM to `version` (0 → fresh insert version 1) — the
// version-PRESERVING online-copy primitive used by the reshard copy pass. The
// WAL logs the actual stored version (the supplied version, or 1 when version==0)
// so a later replay restores it verbatim. keyExpires is the ABSOLUTE per-key
// payload deadline map set + WAL-logged VERBATIM (NOT recomputed now+ttl) so the
// online reshard copy keeps the point's original key deadlines time-stable; nil
// keyExpires (a plain if-absent) is byte-identical to today's behavior.
func (c *Collection) InsertIfAbsentVersion(id uint64, vec []float32, ttl time.Duration, meta Metadata, sparse *SparseVector, keyExpires map[string]uint64, version uint64) (bool, error) {
	if err := c.refuseReadOnly(); err != nil {
		return false, err
	}
	c.startSweeper()
	if c.wal == nil {
		return c.idx.InsertIfAbsentVersion(id, vec, ttl, meta, sparse, keyExpires, version)
	}
	// Staged commit (see RestoreInsert): opMu across {apply + WAL WRITE} only, so
	// the reshard copy pass never becomes the fsync leader holding opMu. A no-op
	// (already live) writes nothing and returns seq 0 — commitWaitStaged(0) is a
	// no-op wait, so the contract "every staged seq is waited on" still holds.
	inserted, seq, err := func() (bool, uint64, error) {
		c.opMu.Lock()
		defer c.opMu.Unlock()
		if err := c.wal.refuseWrite(); err != nil {
			return false, 0, err
		}
		inserted, err := c.idx.InsertIfAbsentVersion(id, vec, ttl, meta, sparse, keyExpires, version)
		if err != nil || !inserted {
			return inserted, 0, err
		}
		// Log the actual stored version so replay restores it verbatim: the supplied
		// version when version-preserving, else 1 (a fresh if-absent insert; HNSW has
		// no in-place vector update).
		logVersion := version
		if logVersion == 0 {
			logVersion = 1
		}
		// Log the ABSOLUTE key deadlines verbatim (nil for a plain if-absent) so a later
		// replay restores them time-stable, mirroring RestoreInsert.
		seq, err := c.wal.appendInsertStaged(id, vec, ttl, meta, sparse, keyExpires, logVersion)
		return inserted, seq, err
	}()
	if err != nil {
		return inserted, err
	}
	return inserted, c.wal.commitWaitStaged(seq)
}

// InsertIfAbsentVersionAt is InsertIfAbsentVersion whose liveness OUTCOME, reclaim,
// and point-TTL deadline are judged against the EXPLICIT leader clock nowMs — the
// replicated-apply variant the vector op handler uses under an apply stamp so
// skewed replicas agree on resurrection and stamp identical deadlines (#4 vector
// TTL determinism).
func (c *Collection) InsertIfAbsentVersionAt(id uint64, vec []float32, ttl time.Duration, meta Metadata, sparse *SparseVector, keyExpires map[string]uint64, version uint64, nowMs int64) (bool, error) {
	if err := c.refuseReadOnly(); err != nil {
		return false, err
	}
	c.startSweeper()
	if c.wal == nil {
		return c.idx.InsertIfAbsentVersionAt(id, vec, ttl, meta, sparse, keyExpires, version, nowMs)
	}
	// Staged commit (see InsertIfAbsentVersion).
	inserted, seq, err := func() (bool, uint64, error) {
		c.opMu.Lock()
		defer c.opMu.Unlock()
		if err := c.wal.refuseWrite(); err != nil {
			return false, 0, err
		}
		inserted, err := c.idx.InsertIfAbsentVersionAt(id, vec, ttl, meta, sparse, keyExpires, version, nowMs)
		if err != nil || !inserted {
			return inserted, 0, err
		}
		logVersion := version
		if logVersion == 0 {
			logVersion = 1
		}
		seq, err := c.wal.appendInsertStaged(id, vec, ttl, meta, sparse, keyExpires, logVersion)
		return inserted, seq, err
	}()
	if err != nil {
		return inserted, err
	}
	return inserted, c.wal.commitWaitStaged(seq)
}

// SetNowFunc propagates a test/advanced wall-clock override (unix millis) to this
// collection's index. nil restores the real clock. Production never calls it. See
// VectorIndex.SetNowFunc.
func (c *Collection) SetNowFunc(fn func() int64) { c.idx.SetNowFunc(fn) }

// Exists delegates to the underlying index's O(1) liveness probe (true for live;
// false for deleted, expired, or never-inserted).
func (c *Collection) Exists(id uint64) bool { return c.idx.Exists(id) }

// startSweeper launches a goroutine that periodically scans the index
// for expired entries and tombstones them. It is called once on first
// insert, gated by sweepStart. Safe to call concurrently.
//
// When Config.SuppressSweep is set (the persistent-cluster / Raft-replicated
// policy) it is a permanent no-op: the wall-clock sweeper's physical removal would
// diverge committed state across replicas at skewed clocks, so expired entries are
// filtered lazily at read time instead (client staleness only). The sweepStart
// Once is still consumed so a later call stays a no-op and lifecycle teardown
// (which nil-checks sweepStop) is unaffected (#4 vector TTL determinism, B3a).
func (c *Collection) startSweeper() {
	if c.cfg.SuppressSweep || c.refuseReadOnly() != nil {
		c.sweepStart.Do(func() {})
		return
	}
	c.sweepStart.Do(func() {
		c.sweepStop = make(chan struct{})
		c.sweepDone = make(chan struct{})
		interval := c.cfg.SweepInterval
		if interval <= 0 {
			interval = defaultSweepInterval
		}
		go c.runSweeper(interval)
	})
}

func (c *Collection) runSweeper(interval time.Duration) {
	defer close(c.sweepDone)
	t := time.NewTicker(interval)
	defer t.Stop()
	for {
		select {
		case <-c.sweepStop:
			return
		case <-t.C:
			c.idx.sweepOnce()
		}
	}
}

// Stop halts the background sweeper. Idempotent; safe to call even if
// startSweeper was never invoked.
func (c *Collection) Stop() {
	if c.sweepStop == nil {
		return
	}
	select {
	case <-c.sweepStop:
		// already closed
	default:
		close(c.sweepStop)
		<-c.sweepDone
	}
}

// Search delegates to the underlying index.
func (c *Collection) Search(query []float32, k int) ([]Result, error) {
	return c.idx.Search(query, k)
}

// SearchFiltered delegates to the underlying index, applying a metadata filter.
func (c *Collection) SearchFiltered(query []float32, k int, filter Filter) ([]Result, error) {
	return c.idx.SearchFiltered(query, k, filter)
}

// SearchInto delegates to the underlying index, appending results onto dst for
// a zero-allocation hot path (see hnsw.SearchInto).
func (c *Collection) SearchInto(dst []Result, query []float32, k int, filter Filter) ([]Result, error) {
	return c.idx.SearchInto(dst, query, k, filter)
}

// HybridSearch delegates to the underlying index, fusing dense + sparse lanes.
func (c *Collection) HybridSearch(dense []float32, sparse SparseVector, k int, opts HybridOpts) ([]Result, error) {
	return c.idx.HybridSearch(dense, sparse, k, opts)
}

// HybridLanes delegates to the underlying index, returning the dense and sparse
// candidate lanes unfused for cross-partition fan-out (see hnsw.HybridLanes).
func (c *Collection) HybridLanes(dense []float32, sparse SparseVector, k int, opts HybridOpts) ([]Result, []Result, error) {
	return c.idx.HybridLanes(dense, sparse, k, opts)
}

// SearchText runs a BM25 full-text search over the indexed $content and returns
// the top-k documents (content + metadata), each carrying its BM25 relevance in
// Score. The filter is honored via the same admit/filter machinery as SearchDocs.
// Returns ErrFullTextDisabled when the collection was not created with FullText.
// Full text is an HNSW-only v1 capability, so a non-HNSW index also reports it
// disabled.
func (c *Collection) SearchText(query string, k int, filter Filter) ([]Document, error) {
	h, ok := c.idx.(*hnsw)
	if !ok || !h.FullTextEnabled() {
		return nil, ErrFullTextDisabled
	}
	pred, err := CompileFilter(filter)
	if err != nil {
		return nil, err
	}
	now := uint64(h.now()) // one clock read for the whole text-lane admission scan
	admit := func(slot uint32) bool { return h.admits(slot, pred, now) }
	res := h.SearchText(query, k, admit)
	return h.fetchDocs(res), nil
}

// HybridText fuses a dense KNN lane with a BM25 full-text lane into the top-k.
// The raw query text is tokenized server-side. opts mirrors HybridSearch (fusion
// method, alpha, RRFK, per-lane pool sizes, filter). Returns ErrFullTextDisabled
// when the collection has no full-text lane.
func (c *Collection) HybridText(dense []float32, query string, k int, opts HybridOpts) ([]Result, error) {
	h, ok := c.idx.(*hnsw)
	if !ok || !h.FullTextEnabled() {
		return nil, ErrFullTextDisabled
	}
	return h.HybridText(dense, query, k, opts)
}

// HybridTextLanes returns the dense and BM25-text candidate lanes UNFUSED for
// cross-partition fan-out (see hnsw.HybridTextLanes). Returns ErrFullTextDisabled
// when the collection has no full-text lane.
func (c *Collection) HybridTextLanes(dense []float32, query string, k int, opts HybridOpts) ([]Result, []Result, error) {
	h, ok := c.idx.(*hnsw)
	if !ok || !h.FullTextEnabled() {
		return nil, nil, ErrFullTextDisabled
	}
	return h.HybridTextLanes(dense, query, k, opts)
}

// CorpusStats returns this collection's CORPUS-WIDE BM25 statistics for query's
// terms — the phase-0 reader of the global-DF (dfs_query_then_fetch) fan-out: the
// live document count n, the total live token count tokenTotal (for avgdl), and the
// per-query-term document frequency df. Returns zero/nil (no error) when full text
// is disabled — a partition without a BM25 lane contributes nothing to the summed
// global stats. See hnsw.CorpusStats.
func (c *Collection) CorpusStats(query string) (n int, tokenTotal uint64, df map[uint32]int) {
	h, ok := c.idx.(*hnsw)
	if !ok || !h.FullTextEnabled() {
		return 0, 0, nil
	}
	return h.CorpusStats(query)
}

// SearchTextGlobal runs a BM25 full-text search scored with coordinator-supplied
// GLOBAL corpus stats g (phase 1 of the global-DF fan-out): this shard's local
// postings, the global IDF. Returns the top-k Results (id + Score). Returns
// ErrFullTextDisabled when the collection has no full-text lane. See
// hnsw.SearchTextGlobal.
func (c *Collection) SearchTextGlobal(query string, k int, filter Filter, g BM25GlobalStats) ([]Result, error) {
	h, ok := c.idx.(*hnsw)
	if !ok || !h.FullTextEnabled() {
		return nil, ErrFullTextDisabled
	}
	pred, err := CompileFilter(filter)
	if err != nil {
		return nil, err
	}
	now := uint64(h.now()) // one clock read for the whole text-lane admission scan
	admit := func(slot uint32) bool { return h.admits(slot, pred, now) }
	return h.SearchTextGlobal(query, k, admit, g), nil
}

// SearchTextGlobalDocs is SearchTextGlobal returning ENRICHED documents (content +
// metadata + the global BM25 Score), mirroring SearchText's enrichment so the
// vector_search_text handler's global-DF phase-1 reply is wire-identical in shape
// to its local reply (both EncodeVectorDocs). The text lane scores this shard's
// LOCAL postings with the injected GLOBAL stats g. Returns ErrFullTextDisabled when
// the collection has no full-text lane.
func (c *Collection) SearchTextGlobalDocs(query string, k int, filter Filter, g BM25GlobalStats) ([]Document, error) {
	h, ok := c.idx.(*hnsw)
	if !ok || !h.FullTextEnabled() {
		return nil, ErrFullTextDisabled
	}
	pred, err := CompileFilter(filter)
	if err != nil {
		return nil, err
	}
	now := uint64(h.now()) // one clock read for the whole text-lane admission scan
	admit := func(slot uint32) bool { return h.admits(slot, pred, now) }
	res := h.SearchTextGlobal(query, k, admit, g)
	return h.fetchDocs(res), nil
}

// HybridTextLanesGlobal returns the dense and BM25-text candidate lanes UNFUSED,
// with the text lane scored against the coordinator-supplied GLOBAL stats g (the
// global-DF fan-out's phase 1). Returns ErrFullTextDisabled when the collection has
// no full-text lane. See hnsw.HybridTextLanesGlobal.
func (c *Collection) HybridTextLanesGlobal(dense []float32, query string, k int, opts HybridOpts, g BM25GlobalStats) ([]Result, []Result, error) {
	h, ok := c.idx.(*hnsw)
	if !ok || !h.FullTextEnabled() {
		return nil, nil, ErrFullTextDisabled
	}
	denseRes, textRes, _, err := h.HybridTextLanesGlobal(dense, query, k, opts, g)
	return denseRes, textRes, err
}

// SearchMMR delegates to the underlying index, re-ranking results for diversity
// via Maximal Marginal Relevance.
func (c *Collection) SearchMMR(query []float32, k int, opts MMROpts) ([]Result, error) {
	return c.idx.SearchMMR(query, k, opts)
}

// Recommend delegates to the underlying index, searching from a query
// synthesized out of positive/negative example ids.
func (c *Collection) Recommend(k int, opts RecommendOpts) ([]Result, error) {
	return c.idx.Recommend(k, opts)
}

// Discover delegates to the underlying index, steering results with context
// pairs.
func (c *Collection) Discover(k int, opts DiscoverOpts) ([]Result, error) {
	return c.idx.Discover(k, opts)
}

// DiscoverVecs delegates to the underlying index's resolved-vectors discovery
// path (the Query API leaf form): the target + context-pair example vectors are
// already resolved (the coordinator embeds them), so the index runs the discover
// scorer over its candidates without per-call id resolution.
func (c *Collection) DiscoverVecs(k int, opts DiscoverVecsOpts) ([]Result, error) {
	return c.idx.DiscoverVecs(k, opts)
}

// RecommendVecs delegates to the underlying index's BEST_SCORE recommend path (the
// Query API leaf form): the positive/negative example vectors are already resolved
// (the coordinator embeds them), so the index seeds the pool + runs the bestScore
// scorer over its candidates without per-call id resolution.
func (c *Collection) RecommendVecs(k int, opts RecommendVecsOpts) ([]Result, error) {
	return c.idx.RecommendVecs(k, opts)
}

// BuildConcurrent bulk-loads an empty collection from ids/vecs using `workers`
// goroutines (0 = GOMAXPROCS), exploiting multiple cores for the HNSW build.
// See hnsw.BuildConcurrent for constraints (empty index, heap storage, no
// TTL/metadata/sparse).
//
// A bulk build is not logged. On a log-backed collection, a write logged after
// it and before a checkpoint covers it replays, after a crash, against a state
// without the build. CollectionStore.BuildStaged therefore builds a listed
// durable collection and checkpoints it under opMu (and poisons the log if
// that fails). These Collection methods do not: a direct caller on a
// log-backed collection must keep writers out until its own checkpoint. A
// log-backed collection whose log is
// poisoned refuses the build like every other write (see wal.refuseWrite): no
// checkpoint can be taken from that state, so the build could never become
// durable.
func (c *Collection) BuildConcurrent(ids []uint64, vecs [][]float32, workers int) error {
	if err := c.refuseReadOnly(); err != nil {
		return err
	}
	if err := c.wal.refuseWrite(); err != nil {
		return err
	}
	return c.idx.BuildConcurrent(ids, vecs, workers)
}

// BuildConcurrentMeta is BuildConcurrent carrying an OPTIONAL per-point payload
// (nil/empty metas, or exactly one entry per id). See hnsw.BuildConcurrentMeta.
// A poisoned log refuses it, as BuildConcurrent states.
func (c *Collection) BuildConcurrentMeta(ids []uint64, vecs [][]float32, metas []Metadata, workers int) error {
	if err := c.refuseReadOnly(); err != nil {
		return err
	}
	if err := c.wal.refuseWrite(); err != nil {
		return err
	}
	return c.idx.BuildConcurrentMeta(ids, vecs, metas, workers)
}

// StageBulk appends (id, vec) pairs to the bulk-load staging buffer. Cheap and
// concurrency-safe (many uploaders can stage in parallel); nothing is indexed
// until BuildStaged. vecs are retained, so the caller must not mutate them.
//
// Every vector must have the collection's Dim; a mismatch returns
// ErrDimMismatch and stages NOTHING from the batch. The check lives here, at the
// shard that owns the config, rather than in a transport: this is the only place
// with the authority to answer it, so every caller of the staging op gets it —
// the REST JSON body, the REST binary wire, the native TCP wire — without any of
// them paying a round-trip to look the dimension up.
//
// BuildConcurrent enforces the same rule, but only when the build finally runs:
// a wrong-dim vector accepted here would be discovered after the whole corpus
// had been staged, failing the entire load instead of the one bad request.
//
// SCOPE — this catches a UNIFORM batch whose dim is wrong for the collection. It
// does NOT catch a RAGGED batch (vectors of differing lengths within one call),
// even though the loop below would reject one, because no remote request can
// deliver a ragged batch here: ops.DecodeBulkStageArgs materializes
// make([]float32, dim) per row from a single wire dim, so anything arriving
// through a transport is uniform by construction. Raggedness is rejected in
// ops.EncodeBulkStageArgs instead, before it can be encoded into shifted rows
// and fabricated ids. (This corrects an earlier claim to the contrary.)
//
// The two checks are deliberately split by what each layer knows: the encoder
// owns "is this batch self-consistent", which needs only the batch; this method
// owns "does it fit this collection", which needs the config and nothing else.
func (c *Collection) StageBulk(ids []uint64, vecs [][]float32) error {
	if err := c.refuseReadOnly(); err != nil {
		return err
	}
	return c.StageBulkPayloads(ids, vecs, nil)
}

// StageBulkPayloads is StageBulk with an OPTIONAL per-point payload: metas is
// either nil (vectors only — byte-identical to StageBulk, and the staging buffer
// grows no payload column at all) or exactly len(ids) long, with a nil entry for
// each point that carries no payload. Retained like vecs, so the caller must not
// mutate them.
//
// The payloads are applied by the BUILD, in its single-threaded placement pass
// (see hnsw.BuildConcurrentMeta) — which is what lets a filtered workload use the
// multi-core bulk path at all instead of falling back to one indexed insert per
// point. Everything StageBulk documents about dimension checking applies here
// unchanged.
func (c *Collection) StageBulkPayloads(ids []uint64, vecs [][]float32, metas []Metadata) error {
	if err := c.refuseReadOnly(); err != nil {
		return err
	}
	// THE FULL GATE, HERE, EVEN THOUGH BuildConcurrentMeta RUNS IT AGAIN.
	// BuildStaged takes the staged slices and CLEARS the buffer before it calls
	// the engine, so a record that got past staging is discovered with the
	// caller's whole staged batch already gone. Rejecting at stage time keeps the
	// buffer intact and names the offending row while the caller can still fix it
	// — the same reason the dimension check is here rather than only in the
	// builder. See TestStagedBatchSurvivesARejectedRecord.
	if err := checkRecordValuesAll(metas); err != nil {
		return err
	}
	// NILNESS here, LENGTH in BuildConcurrentMeta, and the difference is deliberate.
	// This function has to decide whether to MATERIALIZE the payload column, and
	// only nil can mean "this caller has no payload column at all" — an empty
	// non-nil slice paired with a non-empty batch is a caller that meant to send
	// payloads and sent the wrong number, which is worth an error rather than a
	// silent vectors-only stage. The builder has no column to materialize and only
	// has to decide whether to INDEX metas[i], for which empty and nil are the same
	// answer; guarding on nilness there would index metas[0] of a zero-length slice
	// (see TestBulkPayloadEmptyColumnIsVectorsOnly).
	if metas != nil && len(metas) != len(ids) {
		return ErrBuildMetaLenMismatch
	}
	dim := c.Config().Dim
	for i, v := range vecs {
		if len(v) != dim {
			return fmt.Errorf("vector: staged vector %d has length %d, collection Dim is %d: %w",
				i, len(v), dim, ErrDimMismatch)
		}
	}
	c.stageMu.Lock()
	// The payload column is materialized on first use and kept dense from then on
	// — see stageMetas. Backfilling here (rather than at build time) keeps the
	// alignment invariant local to the one function that can break it.
	if metas != nil && c.stageMetas == nil && len(c.stageIDs) > 0 {
		c.stageMetas = make([]Metadata, len(c.stageIDs))
	}
	c.stageIDs = append(c.stageIDs, ids...)
	c.stageVecs = append(c.stageVecs, vecs...)
	switch {
	case metas != nil:
		c.stageMetas = append(c.stageMetas, metas...)
	case c.stageMetas != nil:
		// A vectors-only batch arriving after a payload-bearing one still has to
		// occupy its own rows in the column, or every later payload lands on the
		// wrong point.
		c.stageMetas = append(c.stageMetas, make([]Metadata, len(ids))...)
	}
	c.stageMu.Unlock()
	return nil
}

// BuildStaged builds everything staged so far into the index in one concurrent
// pass (workers=0 → GOMAXPROCS) and clears the buffer, applying any staged
// payloads as part of the build. The index must be empty (bulk load is the
// initial-load path); see hnsw.BuildConcurrentMeta. A no-op when nothing is
// staged.
//
// A poisoned log refuses it, as BuildConcurrent states, before the buffer is
// taken, so the staged batch is kept.
func (c *Collection) BuildStaged(workers int) error {
	if err := c.refuseReadOnly(); err != nil {
		return err
	}
	if err := c.wal.refuseWrite(); err != nil {
		return err
	}
	_, err := c.buildStaged(workers)
	return err
}

// buildStaged takes the staged batch and builds it, reporting whether anything
// was staged. The caller has run the refusals; see BuildStaged.
func (c *Collection) buildStaged(workers int) (bool, error) {
	c.stageMu.Lock()
	ids, vecs, metas := c.stageIDs, c.stageVecs, c.stageMetas
	c.stageIDs, c.stageVecs, c.stageMetas = nil, nil, nil
	c.stageMu.Unlock()
	if len(ids) == 0 {
		return false, nil
	}
	return true, c.idx.BuildConcurrentMeta(ids, vecs, metas, workers)
}

// Upsert inserts or replaces the record for id with the given vector, document
// content, TTL, metadata, and sparse vector — the RAG-store write path. Content
// is retrievable via SearchDocs and survives persistence. With a WAL the replace
// is one atomic index step logged as one insert record (see upsertLogged);
// without one it is delete-then-insert (HNSW has no in-place vector update).
func (c *Collection) Upsert(id uint64, vec []float32, content string, ttl time.Duration, meta Metadata, sparse *SparseVector) error {
	_, err := c.UpsertCAS(id, vec, content, ttl, meta, sparse, CASCond{})
	return err
}

// UpsertKeyTTL is Upsert carrying an OPTIONAL per-key payload TTL map (key ->
// RELATIVE ms) set on the fresh point. Empty/nil behaves exactly like Upsert.
func (c *Collection) UpsertKeyTTL(id uint64, vec []float32, content string, ttl time.Duration, meta Metadata, sparse *SparseVector, keyTTLMs map[string]int64) error {
	_, err := c.UpsertCASKeyTTL(id, vec, content, ttl, meta, sparse, keyTTLMs, CASCond{})
	return err
}

// UpsertCAS is Upsert with an optimistic-CAS precondition. Because a replace
// resets the version (HNSW has no in-place vector update), the precondition is
// checked against the point's CURRENT version (before the replace) under opMu,
// then the replace runs and the resulting version is returned. A mismatch
// returns ErrVersionConflict with NO mutation. The fresh-insert version is
// always 1.
func (c *Collection) UpsertCAS(id uint64, vec []float32, content string, ttl time.Duration, meta Metadata, sparse *SparseVector, cas CASCond) (uint64, error) {
	return c.UpsertCASKeyTTL(id, vec, content, ttl, meta, sparse, nil, cas)
}

// UpsertCASKeyTTL is UpsertCAS carrying an OPTIONAL per-key payload TTL map (key
// -> RELATIVE ms) set on the fresh point. The engine computes the absolute
// deadlines; the WAL logs them so replay restores them verbatim. Empty/nil
// keyTTLMs is the zero-overhead path.
func (c *Collection) UpsertCASKeyTTL(id uint64, vec []float32, content string, ttl time.Duration, meta Metadata, sparse *SparseVector, keyTTLMs map[string]int64, cas CASCond) (uint64, error) {
	if err := c.refuseReadOnly(); err != nil {
		return 0, err
	}
	// THE FULL GATE, HERE, EVEN THOUGH insertBody RUNS IT AGAIN. Upsert without a
	// log is delete-then-insert, and the delete below is irreversible: downgrade
	// this to checkRecordValuesSize and a malformed record deletes the existing
	// point and only THEN fails inside c.idx.Insert, so a REFUSED write destroys
	// the data it was replacing. That is the one shape of this bug that is worse
	// than the poison the gate prevents, so this path decodes the record twice on
	// purpose.
	// See checkRecordValues' doc and TestRecordValidationCountPerWrite.
	if err := checkRecordValues(meta); err != nil {
		return 0, err
	}
	c.startSweeper()
	if c.wal == nil {
		// Without a log: delete-then-insert, unchanged (the CAS judged against the
		// version before the delete; passing it to the insert would re-check it
		// against the post-delete version of 0).
		c.opMu.Lock()
		defer c.opMu.Unlock()
		if cas.Has {
			_, _, _, _, cur, _ := c.idx.Get(id) // current version (0 if absent)
			if cur != cas.Expected {
				return 0, ErrVersionConflict
			}
		}
		_, _ = c.idx.Delete(id, CASCond{})
		version, _, err := c.idx.Insert(id, vec, ttl, withContent(meta, content), sparse, keyTTLMs, CASCond{})
		return version, err
	}
	return c.upsertLogged(id, vec, content, ttl, meta, sparse, func(m Metadata) (uint64, map[string]uint64, error) {
		return c.idx.replaceInsert(id, vec, ttl, m, sparse, keyTTLMs, cas, false, 0)
	})
}

// upsertLogged is the replace of a log-backed collection: apply replaces the
// point in the index in ONE step (VectorIndex.replaceInsert, which refuses
// without touching the old point), and the result is logged as ONE insert record,
// which replay applies as "the id now holds this point" (restoreReplace). There
// is no delete record, so no interruption — a kill, a torn tail, a short write, a
// failed fsync — can leave a log that deletes the old version without adding the
// new one: a reopen holds one or the other, and the new one once acknowledged.
//
// A failure to log after apply has replaced the point in memory leaves memory
// AHEAD of the log. A failed write already poisons the log; any other append
// error (an encode failure, which checkRecordValues makes unreachable) poisons it
// here, so the in-memory state the caller was refused is never checkpointed (see
// writeSnapshotFile) and a reopen holds the log's state: the old version.
//
// opMu is held across {apply + WAL WRITE} only, scoped to a closure (see
// InsertCASKeyTTL) so a panic inside apply or the append still unlocks it, then
// released before the durability wait so concurrent writers group-commit.
func (c *Collection) upsertLogged(id uint64, vec []float32, content string, ttl time.Duration, meta Metadata, sparse *SparseVector, apply func(Metadata) (uint64, map[string]uint64, error)) (uint64, error) {
	version, seq, err := func() (uint64, uint64, error) {
		c.opMu.Lock()
		defer c.opMu.Unlock()
		if err := c.wal.refuseWrite(); err != nil {
			return 0, 0, err
		}
		m := withContent(meta, content)
		// An apply that fails late, by error or panic, has freed the point it was
		// replacing, with no record in the log. Poison the log then, so that no
		// checkpoint makes that permanent and a reopen restores the old point. The
		// index counts these, since the id being gone could also be its TTL.
		lost := c.idx.lostReplaces()
		defer func() {
			if c.idx.lostReplaces() != lost {
				c.wal.poisoned.Store(true)
			}
		}()
		version, keyExpires, err := apply(m)
		if err != nil {
			return 0, 0, err
		}
		seq, err := c.wal.appendInsertStaged(id, vec, ttl, m, sparse, keyExpires, version)
		if err != nil {
			c.wal.poisoned.Store(true)
			return 0, 0, err
		}
		return version, seq, nil
	}()
	if err != nil {
		return 0, err
	}
	if err := c.wal.commitWaitStaged(seq); err != nil {
		return 0, err
	}
	return version, nil
}

// SearchDocs runs a filtered KNN search and returns each hit enriched with its
// stored content and user metadata — one call instead of search-then-fetch.
func (c *Collection) SearchDocs(query []float32, k int, filter Filter) ([]Document, error) {
	res, err := c.idx.SearchFiltered(query, k, filter)
	if err != nil {
		return nil, err
	}
	return c.idx.fetchDocs(res), nil
}

// SearchGroups runs a group-by-document search: it collapses KNN hits sharing a
// metadata field value into groups, returning the top-k groups (best member
// first) with up to opts.GroupSize hits each. See hnsw.SearchGroups.
func (c *Collection) SearchGroups(query []float32, k int, opts GroupOpts) ([]Group, error) {
	return c.idx.SearchGroups(query, k, opts)
}

// GroupCandidates returns the top-(opts.FetchK) candidate documents for a
// group-by-document search WITHOUT grouping — used by the cross-partition
// coordinator for exact group fan-out. See hnsw.GroupCandidates.
func (c *Collection) GroupCandidates(query []float32, opts GroupOpts) ([]Document, error) {
	return c.idx.GroupCandidates(query, opts)
}

// ScrollDocs lists live documents matching filter (zero filter = all), enriched
// with content + metadata, up to limit (0 = no cap). A query-less listing used
// by framework adapters. See hnsw.scrollDocs.
func (c *Collection) ScrollDocs(filter Filter, limit int) ([]Document, error) {
	return c.idx.scrollDocs(filter, limit)
}

// ScrollDocsPage is the cursor-aware scroll: it returns up to limit live docs
// matching filter (zero filter = all) whose id is strictly greater than afterID
// when hasAfter (otherwise from the smallest id), id-ASCENDING. It returns the
// docs, nextAfter (the largest id returned — the next cursor's lower bound), and
// hasMore (true iff the page filled limit AND a further matching-candidate id
// remains). The deep-pagination resume-after-id primitive backing the partition
// fan-out. See hnsw.scrollPage.
func (c *Collection) ScrollDocsPage(filter Filter, afterID uint64, hasAfter bool, limit int) (docs []Document, nextAfter uint64, hasMore bool, err error) {
	pred, err := CompileFilter(filter)
	if err != nil {
		return nil, 0, false, err // fail loud on a malformed filter (matches ScrollDocs)
	}
	docs, nextAfter, hasMore = c.idx.scrollPage(filter, pred, nil, nil, afterID, 0, hasAfter, limit)
	return docs, nextAfter, hasMore, nil
}

// ScrollDocsPageOrder is the order_by-aware cursor scroll: it returns up to limit
// live docs matching filter, ordered by the order_by field's (value, id) total order
// (see OrderBy / OrderLess). Points whose order field is missing/non-numeric are
// EXCLUDED. afterKey/afterID is the resume cursor's (value, id) position (the page
// returns rows strictly after it); on page 1 (hasAfter=false) order.StartFrom (when
// set) is the inclusive starting value bound. Returns docs, the last collected id
// (nextAfter), and hasMore. The order field travels in each Document's Metadata so
// the coordinator can read the last doc's order value for the v2 next-cursor.
//
// order == nil falls back to the plain id-ascending ScrollDocsPage path (so callers
// can pass a possibly-nil order uniformly).
func (c *Collection) ScrollDocsPageOrder(filter Filter, order *OrderBy, afterID uint64, afterKey float64, hasAfter bool, limit int) (docs []Document, nextAfter uint64, hasMore bool, err error) {
	pred, err := CompileFilter(filter)
	if err != nil {
		return nil, 0, false, err
	}
	docs, nextAfter, hasMore = c.idx.scrollPage(filter, pred, nil, order, afterID, afterKey, hasAfter, limit)
	return docs, nextAfter, hasMore, nil
}

// ScanVectors returns every live record (id, vec, remaining TTL, metadata,
// sparse) as self-contained, deep-copied ScanRecords — the read primitive an
// offline resplit uses to re-insert each vector into a re-hashed generation.
// Liveness matches ScrollDocs (tombstoned/expired records are excluded). See
// hnsw.scanVectors.
func (c *Collection) ScanVectors() []ScanRecord { return c.idx.scanVectors() }

// DeleteByFilter deletes every record whose metadata matches filter (e.g. all
// chunks of a document), returning the count removed. The deletes are WAL-logged.
// A zero/match-all filter is rejected (ErrEmptyFilter).
func (c *Collection) DeleteByFilter(filter Filter) (int, error) {
	if err := c.refuseReadOnly(); err != nil {
		return 0, err
	}
	// A poisoned log refuses the call before the match, as DeleteCAS does for an
	// absent id: after a delete whose sync failed, a retry that matches nothing
	// would otherwise report a clean batch for points a restart brings back.
	if err := c.wal.refuseWrite(); err != nil {
		return 0, err
	}
	pred, err := CompileFilter(filter)
	if err != nil {
		return 0, err
	}
	if filter.IsZero() || pred == nil {
		return 0, ErrEmptyFilter
	}
	// Gather matching ids from the index, then delete via the WAL-aware path.
	ids, err := c.idx.matchingIDs(filter, pred)
	if err != nil {
		return 0, err
	}
	n := 0
	for _, id := range ids {
		// Use the error-returning delete: a durability failure mid-batch (WAL
		// append/fsync error, or a poisoned WAL) must surface, not report a clean
		// batch. Return the count removed so far plus the first error.
		removed, derr := c.DeleteCAS(id, CASCond{})
		if derr != nil {
			return n, derr
		}
		if removed {
			n++
		}
	}
	return n, nil
}

// Delete delegates to the underlying index, logging the delete to the WAL on
// success when one is configured.
func (c *Collection) Delete(id uint64) bool {
	ok, _ := c.DeleteCAS(id, CASCond{})
	return ok
}

// DeleteCAS is Delete with an optimistic-CAS precondition (CASCond{} = no
// precondition). On a mismatch it returns ErrVersionConflict and removed=false
// with no mutation; otherwise removed reports whether id was live. The version is
// dropped with the point (a later reinsert starts at 1).
func (c *Collection) DeleteCAS(id uint64, cas CASCond) (bool, error) {
	if err := c.refuseReadOnly(); err != nil {
		return false, err
	}
	if c.wal == nil {
		return c.idx.Delete(id, cas)
	}
	// opMu is held across {apply + WAL WRITE} only, scoped to a closure (see
	// InsertCASKeyTTL) so a panic inside idx.Delete or the WAL append still
	// unlocks opMu via the deferred Unlock instead of leaking it forever. The
	// durability wait runs OUTSIDE opMu: a deleting writer used to become the
	// fsync leader while holding the collection's op lock, which stalled every
	// staged writer behind it AND serialized delete-heavy workloads into one
	// fsync per delete. Now concurrent deletes overlap in commitWaitStaged and
	// batch into a shared flight exactly like inserts.
	var ok bool
	var seq uint64
	err := func() error {
		c.opMu.Lock()
		defer c.opMu.Unlock()
		if err := c.wal.refuseWrite(); err != nil {
			return err
		}
		var derr error
		ok, derr = c.idx.Delete(id, cas)
		if derr != nil {
			return derr
		}
		if ok {
			// Propagate the WAL append error (mirrors InsertCASKeyTTL). Replay is
			// idempotent — a torn/duplicate delete record on replay is tolerated —
			// but that is NOT a licence to swallow a durability FAILURE: a client
			// acked on a delete whose record never reached disk would see the point
			// resurrect after a crash. A real append error fails the delete.
			var serr error
			seq, serr = c.wal.appendDeleteStaged(id)
			if serr != nil {
				return serr
			}
		}
		return nil
	}()
	if err != nil {
		return false, err
	}
	// Wait outside opMu. seq == 0 means nothing was staged (no-op delete: id was
	// not live) — commitWaitStaged(0) is a legit no-op returning nil, so a
	// not-removed delete stays a success. A real fsync failure propagates.
	if werr := c.wal.commitWaitStaged(seq); werr != nil {
		return false, werr
	}
	return ok, nil
}

// Get retrieves the live record for id (deep-copied vector + payload + sparse +
// remaining TTL); ok is false for an absent/tombstoned/expired point. A pure read
// — never WAL-logged. See hnsw.Get (incl. the cosine-normalized-vector caveat).
func (c *Collection) Get(id uint64) (vec []float32, meta Metadata, ttl time.Duration, sparse *SparseVector, version uint64, ok bool) {
	return c.idx.Get(id)
}

// GetInto is Get that appends the vector into the caller-owned scratch dst
// (passed as dst[:0]) instead of allocating a fresh []float32 each call — the
// dense-read analogue of cache.GetInto. A hot-loop caller reusing one buffer
// pays zero allocations for the vector copy. See VectorIndex.GetInto for the
// aliasing and PQDropVecs caveats.
func (c *Collection) GetInto(dst []float32, id uint64) (vec []float32, meta Metadata, ttl time.Duration, sparse *SparseVector, version uint64, ok bool) {
	return c.idx.GetInto(dst, id)
}

// projectedGetter is the optional projection-aware get an index may implement so a
// batch reader can skip the dense/meta/sparse copies for projections it will
// discard. hnsw and ivf implement it; GetProjected type-asserts and falls back to a
// full Get for any index that does not (e.g. gpuIndex).
type projectedGetter interface {
	GetProjected(id uint64, withVec, withPayload bool) (vec []float32, meta Metadata, ttl time.Duration, sparse *SparseVector, version uint64, ok bool)
}

// GetProjected is Get that skips the copies for unrequested projections: with
// withVec=false the dense vector is not copied, with withPayload=false the meta map
// and sparse vector are not cloned. It is the batch-read fast path (a
// vector_get_batch with with_vector=false no longer allocates a per-point vector
// copy). Indexes that implement projectedGetter (hnsw, ivf) do the skip at the
// source; any other index falls back to a full Get with the unrequested projections
// dropped after the fact (correct, just not allocation-optimal). Semantics otherwise
// match Get.
func (c *Collection) GetProjected(id uint64, withVec, withPayload bool) (vec []float32, meta Metadata, ttl time.Duration, sparse *SparseVector, version uint64, ok bool) {
	if pg, okIface := c.idx.(projectedGetter); okIface {
		return pg.GetProjected(id, withVec, withPayload)
	}
	vec, meta, ttl, sparse, version, ok = c.idx.Get(id)
	if !withVec {
		vec = nil
	}
	if !withPayload {
		meta, sparse = nil, nil
	}
	return vec, meta, ttl, sparse, version, ok
}

// SetPayload merges patch into id's payload (patch keys overwrite/add). The
// engine computes the resulting full payload (reindexing the payload index
// atomically), and on a WAL-mode collection that exact resulting payload is
// logged — so engine and WAL agree on what was applied. Returns ErrIDNotFound
// for an absent/tombstoned/expired point. Does not change the vector or TTL.
func (c *Collection) SetPayload(id uint64, patch Metadata, keyTTLMs map[string]int64) error {
	_, err := c.SetPayloadCAS(id, patch, keyTTLMs, CASCond{})
	return err
}

// SetPayloadCAS is SetPayload with an optimistic-CAS precondition; it returns the
// resulting version on success and ErrVersionConflict (no mutation) on a mismatch.
func (c *Collection) SetPayloadCAS(id uint64, patch Metadata, keyTTLMs map[string]int64, cas CASCond) (uint64, error) {
	return c.payloadOpCAS(cas, func(cc CASCond) (Metadata, map[string]uint64, uint64, error) {
		return c.idx.SetPayload(id, patch, keyTTLMs, cc)
	}, id)
}

// OverwritePayload replaces id's entire payload with meta. WAL-logs the resulting
// payload on a WAL-mode collection. Returns ErrIDNotFound for a dead point.
func (c *Collection) OverwritePayload(id uint64, meta Metadata, keyTTLMs map[string]int64) error {
	_, err := c.OverwritePayloadCAS(id, meta, keyTTLMs, CASCond{})
	return err
}

// OverwritePayloadCAS is OverwritePayload with an optimistic-CAS precondition.
func (c *Collection) OverwritePayloadCAS(id uint64, meta Metadata, keyTTLMs map[string]int64, cas CASCond) (uint64, error) {
	return c.payloadOpCAS(cas, func(cc CASCond) (Metadata, map[string]uint64, uint64, error) {
		return c.idx.OverwritePayload(id, meta, keyTTLMs, cc)
	}, id)
}

// DeletePayloadKeys removes the listed keys from id's payload (absent keys =
// no-op). WAL-logs the resulting payload. Returns ErrIDNotFound for a dead point.
func (c *Collection) DeletePayloadKeys(id uint64, keys []string) error {
	_, err := c.DeletePayloadKeysCAS(id, keys, CASCond{})
	return err
}

// DeletePayloadKeysCAS is DeletePayloadKeys with an optimistic-CAS precondition.
func (c *Collection) DeletePayloadKeysCAS(id uint64, keys []string, cas CASCond) (uint64, error) {
	return c.payloadOpCAS(cas, func(cc CASCond) (Metadata, map[string]uint64, uint64, error) {
		return c.idx.DeletePayloadKeys(id, keys, cc)
	}, id)
}

// ClearPayload removes all of id's payload. WAL-logs the resulting (empty)
// payload. Returns ErrIDNotFound for a dead point.
func (c *Collection) ClearPayload(id uint64) error {
	_, err := c.ClearPayloadCAS(id, CASCond{})
	return err
}

// ClearPayloadCAS is ClearPayload with an optimistic-CAS precondition.
func (c *Collection) ClearPayloadCAS(id uint64, cas CASCond) (uint64, error) {
	return c.payloadOpCAS(cas, func(cc CASCond) (Metadata, map[string]uint64, uint64, error) {
		return c.idx.ClearPayload(id, cc)
	}, id)
}

// SetPayloadCASAt / OverwritePayloadCASAt / DeletePayloadKeysCASAt /
// ClearPayloadCASAt are the ...At variants the replicated apply path uses under a
// leader apply stamp: the engine judges the per-key deadline computation (Set/
// Overwrite) AND the dead-point liveness gate against nowMs, so every replica
// stamps byte-identical per-key deadlines and agrees on liveness (#4 vector TTL
// determinism). WAL logging (single-node only) is unchanged.
func (c *Collection) SetPayloadCASAt(id uint64, patch Metadata, keyTTLMs map[string]int64, cas CASCond, nowMs int64) (uint64, error) {
	return c.payloadOpCAS(cas, func(cc CASCond) (Metadata, map[string]uint64, uint64, error) {
		return c.idx.SetPayloadAt(id, patch, keyTTLMs, cc, nowMs)
	}, id)
}

func (c *Collection) OverwritePayloadCASAt(id uint64, meta Metadata, keyTTLMs map[string]int64, cas CASCond, nowMs int64) (uint64, error) {
	return c.payloadOpCAS(cas, func(cc CASCond) (Metadata, map[string]uint64, uint64, error) {
		return c.idx.OverwritePayloadAt(id, meta, keyTTLMs, cc, nowMs)
	}, id)
}

func (c *Collection) DeletePayloadKeysCASAt(id uint64, keys []string, cas CASCond, nowMs int64) (uint64, error) {
	return c.payloadOpCAS(cas, func(cc CASCond) (Metadata, map[string]uint64, uint64, error) {
		return c.idx.DeletePayloadKeysAt(id, keys, cc, nowMs)
	}, id)
}

func (c *Collection) ClearPayloadCASAt(id uint64, cas CASCond, nowMs int64) (uint64, error) {
	return c.payloadOpCAS(cas, func(cc CASCond) (Metadata, map[string]uint64, uint64, error) {
		return c.idx.ClearPayloadAt(id, cc, nowMs)
	}, id)
}

// MutatePayloadRecordCAS applies fn to the operate record stored under key in
// id's payload, atomically with the CAS check and the version bump, and WAL-logs
// the RESULTING payload (a replace, not a merge) exactly as every other payload
// mutation does. A deliberate no-op — fn reporting RecordUnchanged (a failed
// CHECK), or a delete of an already-absent key — writes no WAL record and
// returns the current, unbumped version. Returns ErrIDNotFound for a dead point,
// ErrVersionConflict on a CAS mismatch, ErrPayloadKeyNotRecord when the key
// holds a non-record value, ErrRecordTooLarge when the resulting record exceeds
// the storage cap, and fn's own error verbatim — in every case with the point
// left exactly as it was.
//
// THE KEY'S DEADLINE IS NOT CONSULTED HERE. Unstamped, `now` is this process's
// own wall clock, and letting it decide whether the record EXISTS would let two
// replicas store different bytes. So an unstamped mutation treats a
// deadline-passed record as PRESENT and passes its deadline through untouched;
// only the *At variant expires the key. See recordKeyPastDeadline
// (vector/record_mutate.go).
func (c *Collection) MutatePayloadRecordCAS(id uint64, key string, fn RecordMutator, cas CASCond) (uint64, error) {
	return c.payloadOpCASChanged(cas, func(cc CASCond) (Metadata, map[string]uint64, uint64, bool, error) {
		return c.idx.MutatePayloadRecord(id, key, fn, cc)
	}, id)
}

// MutatePayloadRecordCASAt is MutatePayloadRecordCAS under a leader apply stamp:
// the engine judges the dead-point liveness gate, the per-key deadline check and
// the stale-deadline drop against nowMs, so every replica reads the same record
// and stores the same bytes (#4 vector TTL determinism).
//
// This is the ONLY variant that may expire the payload key: its clock is the
// leader's stamp, identical on every replica. See recordKeyPastDeadline
// (vector/record_mutate.go) for why the unstamped twin must not.
func (c *Collection) MutatePayloadRecordCASAt(id uint64, key string, fn RecordMutator, cas CASCond, nowMs int64) (uint64, error) {
	return c.payloadOpCASChanged(cas, func(cc CASCond) (Metadata, map[string]uint64, uint64, bool, error) {
		return c.idx.MutatePayloadRecordAt(id, key, fn, cc, nowMs)
	}, id)
}

// DeleteCASAt is DeleteCAS judging the dead-slot liveness gate against the leader
// apply stamp nowMs, so replicas agree on already-dead vs live and keep identical
// tombstone sets (#4 vector TTL determinism).
func (c *Collection) DeleteCASAt(id uint64, cas CASCond, nowMs int64) (bool, error) {
	if err := c.refuseReadOnly(); err != nil {
		return false, err
	}
	if c.wal == nil {
		return c.idx.DeleteAt(id, cas, nowMs)
	}
	// Staged commit-wait, identical in shape to DeleteCAS above: {apply + WAL
	// WRITE} under opMu in a panic-safe closure, durability wait outside so a
	// stamped delete never holds opMu across an fsync.
	var ok bool
	var seq uint64
	err := func() error {
		c.opMu.Lock()
		defer c.opMu.Unlock()
		if err := c.wal.refuseWrite(); err != nil {
			return err
		}
		var derr error
		ok, derr = c.idx.DeleteAt(id, cas, nowMs)
		if derr != nil {
			return derr
		}
		if ok {
			// Propagate the WAL append error (mirrors DeleteCAS / InsertCASKeyTTL):
			// idempotent replay tolerates torn duplicates, but a durability failure
			// must fail the delete, not silently ack it.
			var serr error
			seq, serr = c.wal.appendDeleteStaged(id)
			if serr != nil {
				return serr
			}
		}
		return nil
	}()
	if err != nil {
		return false, err
	}
	// seq == 0 (no-op delete) makes commitWaitStaged a no-op returning nil; a real
	// fsync failure propagates and fails the delete.
	if werr := c.wal.commitWaitStaged(seq); werr != nil {
		return false, werr
	}
	return ok, nil
}

// DeleteByFilterAt is DeleteByFilter judging BOTH the candidate-selection admission
// gate (matchingIDsAt) and each delete against the leader apply stamp nowMs, so a
// replicated delete-by-filter selects and tombstones the SAME id set on every
// replica (#4 vector TTL determinism).
func (c *Collection) DeleteByFilterAt(filter Filter, nowMs int64) (int, error) {
	if err := c.refuseReadOnly(); err != nil {
		return 0, err
	}
	// A poisoned log refuses the call before the match, as DeleteCASAt does for an
	// absent id: after a delete whose sync failed, a retry that matches nothing
	// would otherwise report a clean batch for points a restart brings back.
	if err := c.wal.refuseWrite(); err != nil {
		return 0, err
	}
	pred, err := CompileFilter(filter)
	if err != nil {
		return 0, err
	}
	if filter.IsZero() || pred == nil {
		return 0, ErrEmptyFilter
	}
	ids, err := c.idx.matchingIDsAt(filter, pred, uint64(nowMs)) //nolint:gosec // stamped unix-millis is non-negative
	if err != nil {
		return 0, err
	}
	n := 0
	for _, id := range ids {
		// Surface the first durability failure mid-batch instead of silently
		// reporting a clean batch (mirrors DeleteByFilter).
		ok, derr := c.DeleteCASAt(id, CASCond{}, nowMs)
		if derr != nil {
			return n, derr
		}
		if ok {
			n++
		}
	}
	return n, nil
}

// UpsertCASKeyTTLAt is UpsertCASKeyTTL under a leader apply stamp: it enforces the
// CAS precondition against the STAMP-live version and stamps the point/per-key
// deadlines at nowMs so they are identical on every replica (#4 vector TTL
// determinism). Without a log it tombstones the prior point via DeleteAt (a
// CAS-enforcing stamped delete) and re-inserts via InsertAt; with one it replaces
// atomically and logs one record, as UpsertCASKeyTTL does.
func (c *Collection) UpsertCASKeyTTLAt(id uint64, vec []float32, content string, ttl time.Duration, meta Metadata, sparse *SparseVector, keyTTLMs map[string]int64, cas CASCond, nowMs int64) (uint64, error) {
	if err := c.refuseReadOnly(); err != nil {
		return 0, err
	}
	// The full gate before the tombstone, for the reason UpsertCASKeyTTL states:
	// without a log this path deletes before it inserts, so a size-only check
	// here would let a malformed record destroy the point it was refused from
	// replacing.
	if err := checkRecordValues(meta); err != nil {
		return 0, err
	}
	c.startSweeper()
	if c.wal == nil {
		// Without a log: delete-then-insert, unchanged. DeleteAt enforces the CAS
		// against the stamp-live version with no mutation on a mismatch.
		c.opMu.Lock()
		defer c.opMu.Unlock()
		if _, err := c.idx.DeleteAt(id, cas, nowMs); err != nil {
			return 0, err
		}
		version, _, err := c.idx.InsertAt(id, vec, ttl, withContent(meta, content), sparse, keyTTLMs, CASCond{}, nowMs)
		return version, err
	}
	// One atomic replace logged as one record; see upsertLogged.
	return c.upsertLogged(id, vec, content, ttl, meta, sparse, func(m Metadata) (uint64, map[string]uint64, error) {
		return c.idx.replaceInsert(id, vec, ttl, m, sparse, keyTTLMs, cas, true, uint64(nowMs)) //nolint:gosec // stamped unix-millis is non-negative
	})
}

// payloadOpCASChanged is payloadOpCAS for an op that may legitimately apply
// NOTHING (a record mutation whose CHECK failed): when op reports changed=false
// the version it returns is the current, unbumped one, and no WAL record is
// staged — a no-op must not cost a log entry or move a version a CAS loop is
// watching.
//
// opMu is held across {apply + WAL WRITE} only, scoped to a closure (see
// InsertCASKeyTTL) so a panic inside op or the WAL append still unlocks opMu via
// the deferred Unlock instead of leaking it forever. The durability wait runs
// outside opMu so concurrent payload writers group-commit instead of each paying
// a serialized fsync under the collection's op lock.
func (c *Collection) payloadOpCASChanged(cas CASCond, op func(CASCond) (Metadata, map[string]uint64, uint64, bool, error), id uint64) (uint64, error) {
	if err := c.refuseReadOnly(); err != nil {
		return 0, err
	}
	if c.wal == nil {
		_, _, version, _, err := op(cas)
		return version, err
	}
	var seq, version uint64
	var changed bool
	err := func() error {
		c.opMu.Lock()
		defer c.opMu.Unlock()
		if err := c.wal.refuseWrite(); err != nil {
			return err
		}
		resulting, ke, v, ch, err := op(cas)
		if err != nil {
			return err
		}
		version, changed = v, ch
		if !ch {
			return nil
		}
		seq, err = c.wal.appendSetPayloadStaged(id, resulting, ke, v)
		return err
	}()
	if err != nil {
		return 0, err
	}
	if !changed {
		return version, nil
	}
	if err := c.wal.commitWaitStaged(seq); err != nil {
		return 0, err
	}
	return version, nil
}

// payloadOpCAS is the shared CAS-aware payload-mutation core: it runs the engine
// op (which enforces the CAS precondition + bumps the version) and, on a WAL-mode
// collection, logs the resulting payload + per-key deadlines + version under opMu.
// Returns the resulting version; ErrVersionConflict (or ErrIDNotFound) propagate
// from the engine with no WAL append.
//
// It is the always-changed form every payload mutation other than the record
// mutator takes. Behaviour-preserving: payloadOpCASChanged tests err before it
// reads changed, so the hard-coded true is never consulted on an error path.
func (c *Collection) payloadOpCAS(cas CASCond, op func(CASCond) (Metadata, map[string]uint64, uint64, error), id uint64) (uint64, error) {
	if err := c.refuseReadOnly(); err != nil {
		return 0, err
	}
	return c.payloadOpCASChanged(cas, func(cc CASCond) (Metadata, map[string]uint64, uint64, bool, error) {
		m, ke, v, err := op(cc)
		return m, ke, v, true, err
	}, id)
}

// replayWAL re-applies a WAL's records onto the (just-restored) index. Apply
// errors are ignored — replay is meant to be idempotent on top of the checkpoint.
//
// An index that has dropped its float vectors (PQDropVecs) takes no insert, so
// replay must not ask it to, or it loses the point. A checkpoint of a dropped
// index was taken after its last insert, so it covers every record up to the last
// insert in the log, and those are skipped. An index that is not dropped yet
// keeps its vectors until the replay is over: the deletes replayed so far still
// count toward the training threshold, where the running index may have reclaimed
// them, so it could otherwise drop before the last insert.
func (c *Collection) replayWAL(path string) error {
	skip := 0 // records the checkpoint covers
	if h, ok := c.idx.(*hnsw); ok {
		if h.vecsDropped() {
			n := 0
			if err := replayWAL(path,
				func(uint64, []float32, time.Duration, Metadata, *SparseVector, map[string]uint64, uint64) {
					n++
					skip = n
				},
				func(uint64) { n++ },
				func(uint64, Metadata, map[string]uint64, uint64) { n++ },
			); err != nil {
				return err
			}
		}
		h.holdVecDrop(true)
		defer h.holdVecDrop(false)
	}
	covered := func() bool { skip--; return skip >= 0 }
	return replayWAL(path,
		// An insert record says "after this op the id holds this point": a logged
		// upsert over a live id is ONE such record (see upsertLogged), so replay
		// replaces a live point rather than colliding with it. Every insert record
		// ever logged has that meaning — a plain insert is logged only when the id
		// was absent or dead — so the same rule replays logs written before the
		// change, whose upserts are a delete record and then an insert record. The
		// version is restored VERBATIM (NOT re-bumped); an old WAL record (no
		// version block) replays version 0 → a fresh insert defaults to 1.
		func(id uint64, vec []float32, ttl time.Duration, meta Metadata, sparse *SparseVector, keyExpires map[string]uint64, version uint64) {
			if covered() {
				return
			}
			// Restore the logged absolute per-key deadlines VERBATIM (NOT recomputed
			// now+ttl) so pending key deadlines survive a crash time-stable.
			_ = c.idx.restoreReplace(id, vec, ttl, meta, sparse, keyExpires, version)
		},
		func(id uint64) {
			if !covered() {
				_, _ = c.idx.Delete(id, CASCond{})
			}
		},
		// Replay a payload mutation by restoring the logged resulting payload AND
		// its absolute per-key deadlines AND its version verbatim (RestorePayload
		// reindexes the payload index and does NOT recompute now+ttl or re-bump, so
		// pending key deadlines + the version survive a crash time-stable).
		// Idempotent on top of the checkpoint.
		func(id uint64, meta Metadata, keyExpires map[string]uint64, version uint64) {
			if !covered() {
				_ = c.idx.RestorePayload(id, meta, keyExpires, version)
			}
		},
	)
}

// SavePersist writes the collection's native instant-restart sidecar to
// metaPath (the mmap-backed vectors/graph are flushed in place). Requires a
// Persistent collection; see hnsw.SavePersist for the v1 constraints.
func (c *Collection) SavePersist(metaPath string) error {
	if err := c.refuseReadOnly(); err != nil {
		return err
	}
	return c.idx.SavePersist(metaPath)
}

// Snapshot delegates to the underlying index. For a log-backed collection it
// holds opMu, so no write applies meanwhile, and settles the log first (see
// wal.settle): it refuses (ErrWALPoisoned) while the log is poisoned or when a
// write already applied fails its sync, whoever asks — a store or collection
// backup, a cold-tier eviction — because memory would then be ahead of the log.
// A caller that already holds opMu uses snapshotLocked.
func (c *Collection) Snapshot(w io.Writer) error {
	if c.wal == nil {
		return c.idx.Snapshot(w)
	}
	c.opMu.Lock()
	defer c.opMu.Unlock()
	return c.snapshotLocked(w)
}

// snapshotLocked is Snapshot for a caller that holds opMu (or whose collection
// has no log, or is not yet published).
func (c *Collection) snapshotLocked(w io.Writer) error {
	if err := c.wal.settle(); err != nil {
		return err
	}
	return c.idx.Snapshot(w)
}

// Restore delegates to the underlying index. It writes no log record: it is
// meant for a collection not yet published (a load, a staged restore, a cold
// promotion), which every caller in this package restores into. Restored into a
// published log-backed collection, the state is durable only after a checkpoint.
// CollectionStore.RestoreCollection is the store's path: it stages a new
// collection and publishes it, and for a listed durable collection writes its
// snapshot before it returns.
func (c *Collection) Restore(r io.Reader) error {
	if err := c.refuseReadOnly(); err != nil {
		return err
	}
	return c.idx.Restore(r)
}

// Stats delegates to the underlying index.
func (c *Collection) Stats() Stats { return c.idx.Stats() }

// WritePrometheus writes the collection's stats to w in the Prometheus text
// exposition format, labeled with this collection's name.
func (c *Collection) WritePrometheus(w io.Writer) error {
	return c.idx.Stats().WritePrometheus(w, c.name)
}

// Close delegates to the underlying index and closes the WAL, if any.
func (c *Collection) Close() error {
	// Join the sweeper on every teardown/error path (idempotent, safe before start) so a
	// load-error Close after startSweeper doesn't leak the goroutine. Close holds no lock,
	// so this can't deadlock with the sweeper.
	c.Stop()
	err := c.idx.Close()
	if c.wal != nil {
		if werr := c.wal.close(); werr != nil && err == nil {
			err = werr
		}
	}
	return err
}

// Reclaim physically removes tombstoned vectors and prunes dangling edges.
// Returns the number of slots reclaimed.
func (c *Collection) Reclaim() int {
	if c.refuseReadOnly() != nil {
		return 0 // reclaiming rewrites the stored data, which a read-only collection keeps as it is
	}
	return c.idx.Reclaim()
}

// TombstoneRatio returns the fraction of arena slots that are tombstoned.
// Used by CollectionStore.MaybeReclaim to decide when reclaim is worth running.
func (c *Collection) TombstoneRatio() float64 {
	st := c.idx.Stats()
	total := st.Size + st.Tombstoned
	if total == 0 {
		return 0
	}
	return float64(st.Tombstoned) / float64(total)
}
