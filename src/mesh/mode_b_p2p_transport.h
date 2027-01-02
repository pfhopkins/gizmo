/* mesh/mode_b_p2p_transport.h
 *
 * Point-to-point query/reply transport for the request-driven neighbour loops.
 *
 * Contract:
 *   - No physics in this header or its .cc. Pure transport.
 *   - Self-rank is EXCLUDED from the exchange. Caller handles self locally.
 *   - Payloads are point-to-point.  The round's per-peer counts are ONE collective (MPI_Alltoall in
 *     exchange_counts()), so every rank exchanges counts the same number of times, in the same order
 *     relative to its other collectives.
 *
 * Two layers:
 *
 *   BoundedPeerExchangeCore -- the protocol. It owns the per-peer counts and the
 *   MPI request bookkeeping of one round and nothing else: every payload byte
 *   lives in storage the caller owns and hands in as one pointer per peer. It
 *   allocates no payload memory and assumes no memory space; a pointer handed to
 *   it must simply be one this MPI can send from or receive into. Its metadata
 *   vectors keep their capacity, so one core reused across rounds allocates only
 *   while its peer count grows.
 *
 *   ModeBBoundedExchange<TQuery, TReply> -- the typed, vector-owning form Mode B
 *   has always used. It keeps every buffer it is given or makes until finish(),
 *   so its MPI calls, their order and its overlap are exactly those of the
 *   one-class transport it replaced.
 *
 * Choreography per round (every rank, sender and receiver roles at once):
 *   exchange_counts()       counts exchange (one MPI_Alltoall).
 *   post_query_sends()      Isend every non-empty query payload; the caller's buffers
 *                           must stay valid and unmodified until finish().
 *   post_reply_recvs()      pre-post every reply Irecv, sized by this rank's own sent
 *                           counts (bounded by its own send cap, not by what others do).
 *   select_group()          accumulate WHOLE peers in ascending rank order until the
 *   receive_group()         next would exceed the budget (always >= 1 peer); then
 *                           post + wait that group's query Irecvs into caller storage.
 *   send_group_replies()    Isend the group's replies from caller storage; returns a
 *                           ticket. wait_group_replies(ticket) completes just that
 *                           group's sends, after which its buffers may be reused --
 *                           the bounded double-buffered pipeline needs this. A caller
 *                           that holds its buffers to the end never calls it, and
 *                           finish() waits them instead.
 *   finish()                Waitall remaining query Isends + reply Isends + reply
 *                           Irecvs; byte-assert every reply's size via MPI_Get_count
 *                           (a peer answering with the wrong count is a broken
 *                           protocol, aborted loudly).
 *
 * Deadlock-freedom: group query-Irecv waits are satisfied by peers' query Isends,
 * which depend only on the counts exchange (a collective every rank enters); reply-send waits are
 * satisfied by the origins' pre-posted reply Irecvs, posted BEFORE any rank enters
 * its group loop; finish()'s waits come last. No rank blocks on a send before posting
 * all its receives of the matching class -> the dependency graph is acyclic. Each
 * (sender,receiver) pair exchanges one query payload + one reply payload per round, so
 * the tags stay unambiguous (callers drain every request before the next round begins).
 *
 * Payloads go through MPI as bytes, so a typed payload must be trivially copyable.
 */

#ifndef MODE_B_P2P_TRANSPORT_H
#define MODE_B_P2P_TRANSPORT_H

#include <mpi.h>
#include <algorithm>
#include <vector>
#include <cstddef>
#include <type_traits>
#include <utility>
#include <new>
#include <cstring>
#include <climits>
#include <limits>

#include "../declarations/allvars.h"   /* ThisTask, NTask */

class BoundedPeerExchangeCore {
public:
    /* sent_counts[p] = queries this rank sends to peer p (0 for self).
     * recv_counts[p] = queries this rank receives from peer p. */
    std::vector<int> sent_counts;
    std::vector<int> recv_counts;

    /* Size fixed-size protocol metadata for ntask peers. Returns 0 when granted, 1 when memory was
     * refused. After a successful reserve its fixed-size calls allocate no metadata: a caller that
     * must not fail inside the protocol reserves before it commits to the exchange. */
    int  reserve(int ntask);
    /* Optional capacity-mode metadata preflight, BEFORE advertising queries.
     * Fixed-size callers keep reserve() without these extra allocations. */
    int  reserve_capacity(int ntask);
    /* Give the metadata memory back. */
    void release_storage();

    /* Open a round: forget the previous round's requests, exchange counts.
     * counts_to_peer has NTask entries; the self entry is ignored.
     * When all_round_flags is non-null, piggybacks round_flags into the
     * same MPI_Alltoall (2 ints/peer) and writes their bitwise OR. */
    void exchange_counts(const int *counts_to_peer, double *dt_count_exch = nullptr,
                         int round_flags = 0, int *all_round_flags = nullptr);

    /* query_to_peer[p] holds sent_counts[p] queries of query_bytes each. */
    bool has_payload() const {return has_payload_;}

    void post_query_sends(const void *const *query_to_peer, size_t query_bytes);

    /* reply_from_peer[p] has room for sent_counts[p] replies of reply_bytes each. */
    void post_reply_recvs(void *const *reply_from_peer, size_t reply_bytes);

    /* Capacity-mode replies: capacities are indexed by PEER, are physical byte
     * spans already reserved (wire + decode/device retention) BEFORE queries,
     * and include the caller's scalar fallback/header minimum. Query schema
     * stays uniform even when a rank opts out numerically. reserve_capacity(NTask) must
     * have succeeded before committing the round. No payload allocation here.
     * Fixed-size users keep post_reply_recvs/finish and their exact validator. */
    void post_reply_recvs_capacity(void *const *reply_from_peer, const size_t *capacity_bytes);

    /* The next whole-peer group of incoming queries, ascending rank order, while its
     * (query + reply) payload stays within budget_bytes; always >= 1 peer. A single
     * peer's payload is bounded by that sender's own cap, so an oversized one-peer
     * group cannot exceed one sender bunch. false when every peer has been consumed. */
    bool select_group(size_t budget_bytes, size_t query_bytes, size_t reply_bytes,
                      std::vector<int>& group_peers);

    /* Remaining incoming groups in the current counts exchange, after selection. */
    bool has_more_incoming_groups() const;

    /* Receive the selected group's queries: dst[i] gets recv_counts[group_peers[i]]
     * queries from group_peers[i], in send order. Returns when all have arrived. */
    void receive_group(const std::vector<int>& group_peers, void *const *dst,
                       size_t query_bytes, double *dt_query_recv_wait = nullptr);

    /* Isend the group's replies: src[i] holds recv_counts[group_peers[i]] replies for
     * group_peers[i], one per received query in received order. The storage must stay
     * valid until wait_group_replies(ticket) or finish(). */
    int  send_group_replies(const std::vector<int>& group_peers, const void *const *src,
                            size_t reply_bytes);
    /* Exactly one packet per peer in this group. used_bytes and advertised_cap
     * are indexed by GROUP POSITION. Both lengths must fit MPI's int count.
     * Held bytes cover sized sends until wait_group_replies(ticket) or finish.
     * Returns -1 with NO sends posted if the whole group exceeds held_byte_limit.
     * Caller retains its ready payload, may drain an earlier group, then retries
     * the SAME payload; refusal never authorizes numerical replay after enqueue.
     * A group itself larger than the limit cannot be cured by waiting: its
     * conservative bound must fit before enqueue or use scalar fallback then.
     * The caller also charges ready/pack/retained buffers outside this MPI hold.
     * OWNER answers must not wait for the origin's own outgoing entry replies. */
    int send_group_replies_sized(const std::vector<int>& group_peers, const void *const *src,
                                 const size_t *used_bytes, const size_t *advertised_cap,
                                 size_t held_byte_limit);
    size_t held_sized_reply_bytes() const {return capacity_held_send_bytes;}
    void wait_group_replies(int ticket);

    /* Non-blocking MPI progress nudge on in-flight sends/receives (call only from the MPI thread). */
    void progress();
    /* Constant-time, no MPI calls or allocations; completion flags follow every
     * posting, Testall and blocking drain. Query receives are synchronous groups. */
    bool has_outstanding() const {
        return !query_sends_done || !reply_sends_done ||
               (!reply_recvs_done && !reqs_reply_recv.empty());
    }
    bool has_outstanding_reply_sends() const {return !reply_sends_done;}

    /* Close the round. Every reply_from_peer buffer then holds its sent_counts[p]
     * replies. */
    void finish(size_t reply_bytes, double *dt_reply_finish_wait = nullptr);

    /* Drain, preserve the FIRST completed statuses (including progress/Testall),
     * and return actual bytes by PEER, zero for peers with no posted receive.
     * Caller supplies NTask output slots before any operation. Capacity mode
     * validates only the transport bound; version/header/count/identity/offset
     * checks and complete numerical-row coverage remain the caller's job.
     * All incoming owner replies must be posted before this closing wait. */
    void finish_capacity(size_t *actual_bytes, double *dt_reply_finish_wait = nullptr);

private:
    void drain_reply_requests(double *dt_reply_finish_wait);
    void clear_reply_requests();
    std::vector<size_t>      reply_capacity_bytes;       /* indexed by peer */
    std::vector<size_t>      capacity_reply_group_bytes; /* indexed by ticket */
    std::vector<unsigned char> capacity_reply_sent;      /* one sized send/peer */
    size_t capacity_held_send_bytes = 0;
    bool capacity_reply_mode = false;
    std::vector<int>         send_pairs;
    std::vector<int>         recv_pairs;
    std::vector<MPI_Request> reqs_query_send;
    std::vector<MPI_Request> reqs_reply_recv;
    std::vector<int>         reply_recv_peer;      /* parallel to reqs_reply_recv */
    std::vector<MPI_Status>  reply_recv_status;
    std::vector<MPI_Request> reqs_group_query;
    std::vector<MPI_Request> reqs_reply_send;
    std::vector<int>         reply_send_group_start;   /* ticket -> first request in reqs_reply_send */
    bool has_payload_ = false;
    bool reply_recvs_done = false;
    bool query_sends_done = true, reply_sends_done = true;
    int next_peer = 0;
};

/* Host-only offer/accept scheduler for fixed-record windows. */
enum class PeerWindowStep {Done, More, Stopped};
PeerWindowStep gizmo_peer_window_step(int peers, int send_capacity, int recv_capacity,
                                      int *pending, int *offered, int *send, int *recv, bool stop = false);

/* Host control bits shared by the staged and fixed-window Mode D protocols. */
enum ModeDRoundFlag { MODE_D_MORE_ACTIVES = 1, MODE_D_STOP = 2, MODE_D_MORE_SLICES = 4 };

/* The fixed windows are borrowed from LET. Each rank can contribute at most one
 * window of records in either direction.
 * Query and reply phases use the same record offsets in opposite directions. */
class ModeDWindowExchange {
public:
    struct Slice {int peer, count, offset, first, pin_offset; bool same_node;};
    std::vector<Slice> outgoing, incoming;
    int sent = 0, received = 0;
    int pin_sent = 0, pin_received = 0;

    bool reserve(int ntask, MPI_Comm node_comm = MPI_COMM_NULL);
    int begin(const int *counts, int capacity, int flags);
    int next(int flags);
    void post(const void *send, void *recv, size_t record_bytes, bool replies);
    void post_hybrid(const void *dev_send, const void *pin_send, void *dev_recv, void *pin_recv,
                     size_t record_bytes, bool replies);
    bool poll();
    void wait(size_t record_bytes, bool replies, double *wait_s);
    void transfer(const void *send, void *recv, size_t record_bytes, bool replies, double *wait_s);

private:
    BoundedPeerExchangeCore core;
    void build_slices(const int *send, const int *recv, bool sliced);
    int capacity_ = 0;
    bool completed_ = false;
    MPI_Comm cached_node_comm_ = MPI_COMM_NULL;
    std::vector<unsigned char> same_node_peer;
    std::vector<int> pending, offers, send_slice, recv_slice;
    std::vector<MPI_Request> requests;
    std::vector<MPI_Status> statuses;
};

/* A group's reply count differs from the queries it received: a caller bug, stopped hard. */
void bounded_peer_exchange_reply_count_mismatch(int peer, size_t have, int want);

/* ----------------------------------------------------------------------------------------------------------
 * ModeDSegmentStream -- the same round, carried in fixed-size segments through a fixed set of staging slots.
 *
 * A device-resident call cannot stage a whole round's payload: it moves it through a small fixed staging budget,
 * so every peer's queries and replies are cut into segments of at most `segment_records` records, each led by a
 * header.  The round's count exchange tells both sides every peer's count, so both derive the same segments and
 * nothing about a segment needs to be discovered: each completed inbound segment is checked against its header
 * and its sender, and segments from one sender are handed to the caller strictly in index order (one sender's
 * messages are matched in the order sent, so a segment that completes ahead of its predecessor is simply held
 * until the predecessor is taken; the hold is bounded by the slot count).  Segments to one destination are sent
 * in increasing index, which is what makes that bound hold.
 *
 * Liveness: free inbound slots stay open for any peer's arrived segment, never conditioned on anything this rank
 * still has to send, so every message any rank sends finds a home once its receiver has done local work; the
 * caller must likewise never make taking a received query wait on an outbound send.  On Cray MPICH (Slingshot-11
 * ofi/cxi), inbound slots pre-post MPI_Irecv(MPI_ANY_SOURCE) because MPI_Improbe + MPI_Imrecv can spin with
 * arrived=0 indefinitely after a remote MPI_Isend has completed; on other MPI stacks, owing peers are probed by
 * explicit source (MPI_Improbe + MPI_Imrecv) in rotation.
 *
 * A segment whose length is impossible (not a header plus whole records) is a broken protocol and stops hard; one
 * whose header disagrees with what is expected is handed over marked erroneous, so the caller can answer it and
 * keep draining while the run is stopped collectively.  The stream owns no payload storage and allocates nothing
 * after reserve(). */
struct alignas(32) ModeDSegmentHeader {
    int round, source, index, records, status;   /* status: 0 = clean, 1 = erroneous (replies only) */
};
static_assert(sizeof(ModeDSegmentHeader) == 32, "the segment header is one fixed 32-byte block ahead of the records");

class ModeDSegmentStream {
public:
    static constexpr int SLOTS = 8;   /* per role */
    enum Role {QUERIES_OUT, QUERIES_IN, REPLIES_OUT, REPLIES_IN, ROLES};
    struct Segment {int slot, source, index, records, status;};

    /* Per-peer cursors for ntask peers; 0 when granted.  Nothing allocates after this. */
    int  reserve(int ntask);
    void release_storage();
    /* Each role's SLOTS slots of slot_bytes each, contiguous from base[role]. */
    void attach(char *const base[ROLES], size_t slot_bytes);
    /* Open round `round`: exchange counts (a negative count from any rank is an anomaly every rank learns),
       and derive every segment.  Returns 1 when some rank reported an anomaly: then no payload moves this round. */
    int  begin_round(int round, const int *counts_to_peer, int segment_records, size_t query_bytes, size_t reply_bytes,
                    int flags, int *all_flags);
    int  sent_count(int p) const {return core.sent_counts[p];}
    int  recv_count(int p) const {return core.recv_counts[p];}
    int  segments_to(int p) const;     /* query segments this rank sends to p (= reply segments back) */
    int  segments_from(int p) const;   /* query segments this rank receives from p */
    int  records_in_segment(int count, int index) const;

    bool has_pending_mpi() const {return n_active_ != 0 || posted_[QUERIES_IN] < expected_[QUERIES_IN]
                                                         || posted_[REPLIES_IN] < expected_[REPLIES_IN];}
    void progress();   /* complete what has completed, post receives into free slots */
    char *payload(int role, int slot) const {return base_[role] + (size_t) slot * slot_bytes_ + sizeof(ModeDSegmentHeader);}

    int  free_slots(int role, int *out);   /* every outbound slot whose last send has completed, in slot order; returns how many */
    void send_query_segment(int slot, int dest, int index, int records);
    void send_reply_segment(int slot, int dest, int index, int records, int status);
    /* The next query or reply segment, in each sender's order; false when none is ready. */
    bool next_query_segment(Segment &s) {return next_ready(QUERIES_IN, s);}
    bool next_reply_segment(Segment &s) {return next_ready(REPLIES_IN, s);}
    void release(int role, int slot);   /* an inbound slot the caller has finished copying out of */

    bool round_complete() const;        /* every segment sent, received and released */
    int  errors_seen() const {return errors_;}   /* erroneous segments taken this round */

private:
    struct Slot {int state = 0; int source = -1; int bytes = 0;};   /* 0 free, 1 posted/in flight, 2 completed, held */
    static constexpr int MAX_REQUESTS = ROLES * SLOTS;
    MPI_Request *append_request(int role, int slot);
    MPI_Request requests_[MAX_REQUESTS];
    int request_slots_[MAX_REQUESTS];   /* role * SLOTS + slot */
    int n_active_ = 0;
    bool next_ready(int role, Segment &s);
    void post_receives(int role, int expected_total);
    BoundedPeerExchangeCore core;       /* the count exchange */
    char  *base_[ROLES] = {nullptr, nullptr, nullptr, nullptr};
    size_t slot_bytes_ = 0;
    Slot   slots_[ROLES][SLOTS];
    int    round_ = 0, segment_records_ = 0, errors_ = 0;
    size_t record_bytes_[ROLES] = {0, 0, 0, 0};
    int    expected_[ROLES] = {0, 0, 0, 0};   /* inbound: segments this round; outbound: segments to send */
    int    posted_[ROLES]   = {0, 0, 0, 0};   /* inbound receives posted / outbound sends issued */
    int    taken_[ROLES]    = {0, 0, 0, 0};   /* inbound segments handed to the caller */
    std::vector<int> next_query_from_, next_reply_from_;   /* per sender: the index to hand over next */
    std::vector<int> next_query_to_, next_reply_to_;       /* per destination: the index to send next */
#if !defined(CRAY_MPICH_VERSION)
    std::vector<int> receiving_query_from_, receiving_reply_from_;   /* per sender: segments received/receiving (non-Cray Improbe path) */
    int    probe_start_[2] = {0, 0};                       /* queries, replies: next peer to probe (non-Cray Improbe path) */
#endif
};

template <typename TQuery, typename TReply>
class ModeBBoundedExchange {
    static_assert(std::is_trivially_copyable<TQuery>::value,
                  "TQuery must be trivially copyable for byte-level MPI transfer");
    static_assert(std::is_trivially_copyable<TReply>::value,
                  "TReply must be trivially copyable for byte-level MPI transfer");
    static constexpr size_t kRetainedReplyBytes = 64u * 1024u * 1024u;

    BoundedPeerExchangeCore core;   /* declared first: the count references below bind to it */

public:
    bool has_payload() const {return core.has_payload();}
    bool has_more_incoming_groups() const {return core.has_more_incoming_groups();}

    std::vector<int>& sent_counts = core.sent_counts;
    std::vector<int>& recv_counts = core.recv_counts;

    /* The count references bind to this object's own core: a copy or move would keep them
     * bound to the original. */
    ModeBBoundedExchange() = default;
    ModeBBoundedExchange(const ModeBBoundedExchange&) = delete;
    ModeBBoundedExchange& operator=(const ModeBBoundedExchange&) = delete;

    /* Counts exchange + post all query-payload Isends + all reply Irecvs.
     * `queries_per_peer` is caller-owned and MUST stay alive and unmodified
     * until finish() returns (the Isends read from its storage).
     * queries_per_peer[ThisTask] must be empty.
     * When any_more_rounds_out is non-null, piggybacks my_more_rounds into the
     * same count Alltoall and writes the global continuation flag to *any_more_rounds_out. */
    void begin(const std::vector<std::vector<TQuery>>& queries_per_peer,
               double *dt_count_exch = nullptr)
    {
        begin_impl(queries_per_peer, 0, nullptr, dt_count_exch);
    }

    void begin(const std::vector<std::vector<TQuery>>& queries_per_peer,
               int my_more_rounds, int *any_more_rounds_out,
               double *dt_count_exch = nullptr)
    {
        begin_impl(queries_per_peer, my_more_rounds, any_more_rounds_out, dt_count_exch);
    }

private:
    void begin_impl(const std::vector<std::vector<TQuery>>& queries_per_peer,
                    int my_more_rounds, int *any_more_rounds_out,
                    double *dt_count_exch)
    {
        const int nt = NTask;
        (void) core.reserve(nt);
        recv_replies.resize(nt);
        for(std::vector<TReply>& replies : recv_replies) {replies.clear();}
        held_reply_bufs.clear();
        held_reply_bufs.reserve((size_t) (nt > 0 ? nt : 1));
        if(nt <= 1) {
            core.sent_counts.resize(nt);
            core.recv_counts.resize(nt);
            std::fill(core.sent_counts.begin(), core.sent_counts.end(), 0);
            std::fill(core.recv_counts.begin(), core.recv_counts.end(), 0);
            if(any_more_rounds_out) {*any_more_rounds_out = my_more_rounds ? 1 : 0;}
            return;
        }
        counts_scratch.resize(nt);
        for(int p = 0; p < nt; p++) {
            counts_scratch[p] = (int)queries_per_peer[p].size();
        }
        core.exchange_counts(counts_scratch.data(), dt_count_exch, my_more_rounds, any_more_rounds_out);
        if(!core.has_payload()) {return;}
        send_ptr_scratch.resize(nt);
        recv_ptr_scratch.resize(nt);
        std::fill(send_ptr_scratch.begin(), send_ptr_scratch.end(), nullptr);
        std::fill(recv_ptr_scratch.begin(), recv_ptr_scratch.end(), nullptr);
        for(int p = 0; p < nt; p++) {
            if(p == ThisTask) continue;
            send_ptr_scratch[p] = queries_per_peer[p].data();
        }
        core.post_query_sends(send_ptr_scratch.data(), sizeof(TQuery));
        for(int p = 0; p < nt; p++) {
            if(p == ThisTask || core.sent_counts[p] <= 0) continue;
            recv_replies[p].resize(core.sent_counts[p]);
            recv_ptr_scratch[p] = recv_replies[p].data();
        }
        core.post_reply_recvs(recv_ptr_scratch.data(), sizeof(TReply));
    }

public:

    /* Stage the next whole-peer group of incoming queries (see the core).
     * group_queries[i] holds the envelopes from group_peers[i], in send order. */
    bool next_group(size_t budget_bytes,
                    std::vector<int>& group_peers,
                    std::vector<std::vector<TQuery>>& group_queries,
                    double *dt_query_recv_wait = nullptr)
    {
        group_queries.clear();
        if(!core.select_group(budget_bytes, sizeof(TQuery), sizeof(TReply), group_peers)) {return false;}
        group_queries.resize(group_peers.size());
        group_dst_scratch.resize(group_peers.size());
        for(size_t i = 0; i < group_peers.size(); i++) {
            group_queries[i].resize(core.recv_counts[group_peers[i]]);
            group_dst_scratch[i] = group_queries[i].data();
        }
        core.receive_group(group_peers, group_dst_scratch.data(), sizeof(TQuery), dt_query_recv_wait);
        return true;
    }

    /* Complete C++ metadata admission before a native answer mutates canonical
     * particles. Each peer occurs at most once in the original round. */
    bool prepare_native_reply_group(size_t peers)
    {
        const size_t nt = (size_t)(NTask > 0 ? NTask : 1);
        if(peers > nt || held_reply_bufs.size() > nt - peers || core.reserve(NTask) != 0) {return false;}
        try {
            group_src_scratch.reserve(peers);
            held_reply_bufs.reserve(held_reply_bufs.size() + peers);
        } catch(const std::bad_alloc&) {return false;}
        return true;
    }

    /* Post this group's reply Isends and take OWNERSHIP of the reply buffers so the
     * caller can drop its group storage while the sends stay in flight. They are
     * waited once in finish(), so a group's send completion overlaps the round-end
     * reply wait (and later groups' work) instead of serializing at each group
     * boundary; the cost is reply buffers held per round rather than per group.
     * replies_for_group[i] must hold exactly recv_counts[group_peers[i]] entries. */
    void send_group_replies(const std::vector<int>& group_peers,
                            std::vector<std::vector<TReply>>&& replies_for_group)
    {
        group_src_scratch.resize(group_peers.size());
        for(size_t i = 0; i < group_peers.size(); i++) {
            if(replies_for_group[i].size() != (size_t)core.recv_counts[group_peers[i]]) {
                bounded_peer_exchange_reply_count_mismatch(group_peers[i], replies_for_group[i].size(),
                                                           core.recv_counts[group_peers[i]]);
            }
            /* Hold the buffer (its heap block survives the move) BEFORE the Isend reads it. */
            held_reply_bufs.push_back(std::move(replies_for_group[i]));
            group_src_scratch[i] = held_reply_bufs.back().data();
        }
        (void)core.send_group_replies(group_peers, group_src_scratch.data(), sizeof(TReply));
    }

    /* Non-blocking MPI progress nudge on in-flight sends/receives. */
    void progress() {core.progress();}
    bool has_outstanding() const {return core.has_outstanding();}
    bool has_outstanding_reply_sends() const {return core.has_outstanding_reply_sends();}

    /* Wait out the round; returns recv_replies[p] with exactly sent_counts[p] entries. */
    std::vector<std::vector<TReply>> finish(double *dt_reply_finish_wait = nullptr)
    {
        if(core.has_payload()) {core.finish(sizeof(TReply), dt_reply_finish_wait);}
        for(std::vector<TReply>& replies : held_reply_bufs) {
            if(replies.capacity() > kRetainedReplyBytes / sizeof(TReply)) {
                std::vector<TReply>().swap(replies);
            }
        }
        held_reply_bufs.clear();   /* reply sends drained -- buffers free */
        return std::move(recv_replies);
    }

private:
    std::vector<std::vector<TReply>> recv_replies;
    std::vector<std::vector<TReply>> held_reply_bufs;   /* keep-alive for the reply Isends */
    std::vector<int> counts_scratch;
    std::vector<const void *> send_ptr_scratch;
    std::vector<void *> recv_ptr_scratch;
    std::vector<void *> group_dst_scratch;
    std::vector<const void *> group_src_scratch;
};

/* Forward to the core's EXISTING reviewed capacity protocol-fault policy.
 * Admission OOM is not a protocol fault and never calls this helper. */
void bounded_peer_exchange_capacity_protocol_fault(const char *what, int peer,
                                                   size_t have, size_t bound);

/* A byte-reply companion; ModeBBoundedExchange<TQuery,TReply> stays unchanged.
 * All ranks in this exchange use the same query schema and the existing
 * MORE_ACTIVES/STOP flag bits. Metadata reserve is a caller admission precondition.
 * Mandatory memory refusal stays pre-counts; caller owns its existing error path.
 * The caller owns/holds outgoing queries until finish; this object owns wire,
 * query-window and owner-ready bytes until their respective completion. */
template <typename TQuery>
class ModeBCapacityExchange {
    static_assert(std::is_trivially_copyable<TQuery>::value, "query wire must be trivially copyable");
    struct RawBytes {
        unsigned char *data = nullptr;
        size_t capacity = 0;
        RawBytes() = default;
        RawBytes(const RawBytes &) = delete;
        RawBytes &operator=(const RawBytes &) = delete;
        RawBytes(RawBytes &&other) noexcept : data(other.data), capacity(other.capacity) {
            other.data = nullptr; other.capacity = 0;
        }
        RawBytes &operator=(RawBytes &&other) noexcept {
            if(this != &other) {
                ::operator delete(data); data = other.data; capacity = other.capacity;
                other.data = nullptr; other.capacity = 0;
            }
            return *this;
        }
        ~RawBytes() {::operator delete(data);}
        void release() noexcept {
            ::operator delete(data); data = nullptr; capacity = 0;
        }
        bool reserve(size_t bytes) noexcept {
            if(bytes <= capacity) {return true;}
            auto *p = static_cast<unsigned char *>(::operator new(bytes, std::nothrow));
            if(!p) {return false;}
            ::operator delete(data); data = p; capacity = bytes;
            return true; // raw bytes: no full-capacity initialization
        }
    };
public:
    enum class BeginStatus {Ready, Stopped, Unreserved};
    struct QuerySpan {
        const unsigned char *bytes = nullptr;
        size_t count = 0;
        /* Copy into an ALREADY LIVE caller-owned query object. No raw-storage
         * TQuery lifetime assumption, default construction or hidden allocation. */
        bool copy_query(size_t i, TQuery &out) const noexcept {
            if(i >= count) {return false;}
            std::memcpy(&out, bytes + i * sizeof(TQuery), sizeof(TQuery));
            return true;
        }
    };
    struct ByteSpan {unsigned char *data = nullptr; size_t capacity = 0;};

    ModeBCapacityExchange() = default;
    ModeBCapacityExchange(const ModeBCapacityExchange &) = delete;
    ModeBCapacityExchange &operator=(const ModeBCapacityExchange &) = delete;
    ~ModeBCapacityExchange() {
        if(active_) {fault("capacity wrapper destroyed before owner replies/finish", -1, 1, 0);}
    }

    /* Must succeed in the caller's existing common protocol admission BEFORE
     * any rank begins this exchange. Failure here posts no MPI; it is not a
     * rank-local permission to switch wire type or skip a peer's counts. */
    bool reserve(int ntask) {
        if(active_) {return false;}
        reserved_nt_ = 0; base_reserved_nt_ = 0; max_peer_queries_ = 0;
        no_payload_ready_ = false;
        if(ntask <= 0 || core_.reserve(ntask) != 0) {return false;}
        base_reserved_nt_ = ntask;
        // Capacity/wrapper metadata may fail; BASE count-only STOP stays admitted.
        if(core_.reserve_capacity(ntask) != 0) {return false;}
        try {
            const size_t nt = (size_t)ntask;
            recv_wire_.resize(nt); counts_.resize(nt); recv_caps_.resize(nt);
            actual_.resize(nt); send_ptrs_.resize(nt); recv_ptrs_.resize(nt);
            group_peers_.reserve(nt); group_queries_.reserve(nt); group_dst_.resize(nt);
            group_src_.resize(nt); group_caps_.resize(nt); group_offsets_.resize(nt);
            tickets_.reserve(nt);
        } catch(const std::bad_alloc &) {reserved_nt_ = 0; return false;}
        reserved_nt_ = ntask;
        return true;
    }

    bool base_metadata_ready() const {return base_reserved_nt_ == NTask && NTask > 0;}

    /* Join the SAME counts as normal begin, with zero queries+STOP. Only BASE
     * reserve must have succeeded: no capacity vectors or payload windows used.
     * BASE OOM remains the caller's standard pre-call fatal/error surface. */
    BeginStatus stop_before_payloads(int round_flags = 0, int *all_flags = nullptr,
                                    double *dt_count_exch = nullptr) {
        if(active_) {fault("count-only stop overlaps a live round", -1, 1, 0);}
        if(!base_metadata_ready()) {return BeginStatus::Unreserved;}
        core_.sent_counts.resize((size_t)NTask); // within BASE reserved capacity
        std::fill(core_.sent_counts.begin(), core_.sent_counts.end(), 0);
        int agreed = 0;
        core_.exchange_counts(core_.sent_counts.data(), dt_count_exch,
                              round_flags | MODE_D_STOP, &agreed);
        if(all_flags) {*all_flags = agreed;}
        have_group_ = prepared_ = no_payload_ready_ = false;
        tickets_.clear(); group_peers_.clear(); group_queries_.clear();
        arena_used_ = 0; groups_sent_ = 0;
        return BeginStatus::Stopped;
    }

    /* Mandatory raw query/owner-scalar admission, BEFORE counts. The caller
     * proves max_peer_queries from the existing sender bunch/topology bound.
     * scalar_wire_per_query includes record+scalar+padding+ONE WHOLE packet
     * header per query, a conservative bound for any whole-peer scalar packet.
     * Refusal is local and pre-counts: caller uses its EXISTING stop/error path.
     * It never changes query schema or authorizes skipping committed peers. */
    bool reserve_payloads(size_t max_peer_queries, size_t query_window_queries,
                          size_t scalar_wire_per_query, size_t owner_ready_bytes) {
        if(active_) {return false;}
        max_peer_queries_ = 0;
        if(reserved_nt_ <= 0 || max_peer_queries == 0
           || query_window_queries < max_peer_queries
           || query_window_queries > (size_t)INT_MAX / sizeof(TQuery)
           || scalar_wire_per_query == 0 || owner_ready_bytes > (size_t)INT_MAX
           || max_peer_queries > owner_ready_bytes / scalar_wire_per_query) {return false;}
        if(!query_window_.reserve(query_window_queries * sizeof(TQuery))
           || !owner_ready_.reserve(owner_ready_bytes)) {return false;}
        max_peer_queries_ = max_peer_queries;
        query_window_bytes_ = query_window_queries * sizeof(TQuery);
        scalar_wire_per_query_ = scalar_wire_per_query;
        owner_limit_ = owner_ready_bytes;
        return true;
    }

    /* Origin admission, BEFORE counts and before query.request_kind is frozen.
     * Try optional entry wire first; on false reserve mandatory scalar minimum
     * and request Scalar locally. This adds NO collective or type dispatch.
     * Actual decoded/retained/device capacity is the caller's separate budget. */
    bool reserve_reply_wire(int peer, size_t bytes) {
        return !active_ && reserved_nt_ == NTask && peer >= 0 && peer < reserved_nt_
            && peer != ThisTask && bytes > 0 && bytes <= (size_t)INT_MAX
            && recv_wire_[(size_t)peer].reserve(bytes);
    }

    /* No allocation here or later. All payloads/metadata MUST be admitted above.
     * Unreserved is PRE-counts only and is not a rank-local fallback after peers
     * commit. Root/caller coordinates mandatory scalar/metadata OOM through its
     * existing transport stop/error surface. Optional entry refusal never needs
     * a global admission vote: request_kind already selected Scalar locally.
     * Existing MORE_ACTIVES/STOP flags ride this one ordinary count exchange. */
    BeginStatus begin(const std::vector<std::vector<TQuery>> &queries,
                      const std::vector<size_t> &reply_capacity,
                      int round_flags, int *all_flags = nullptr,
                      double *dt_count_exch = nullptr)
    {
        if(active_) {fault("capacity begin overlaps a live round", -1, 1, 0);}
        if(reserved_nt_ != NTask || reserved_nt_ <= 0 || max_peer_queries_ == 0
           || queries.size() != (size_t)reserved_nt_ || reply_capacity.size() != queries.size()) {
            return BeginStatus::Unreserved;
        }
        std::fill(counts_.begin(), counts_.end(), 0);
        std::fill(recv_caps_.begin(), recv_caps_.end(), 0);
        std::fill(actual_.begin(), actual_.end(), 0);
        std::fill(send_ptrs_.begin(), send_ptrs_.end(), nullptr);
        std::fill(recv_ptrs_.begin(), recv_ptrs_.end(), nullptr);
        group_peers_.clear(); group_queries_.clear(); tickets_.clear();
        have_group_ = prepared_ = no_payload_ready_ = false;
        arena_used_ = 0; groups_sent_ = 0;
        for(int p = 0; p < reserved_nt_; ++p) {
            if(p == ThisTask) {continue;}
            const size_t n = queries[(size_t)p].size();
            if(n > max_peer_queries_ || n > (size_t)INT_MAX / sizeof(TQuery)
               || (n && (reply_capacity[(size_t)p] == 0
                          || reply_capacity[(size_t)p] > (size_t)INT_MAX
                          || reply_capacity[(size_t)p] > recv_wire_[(size_t)p].capacity))) {
                return BeginStatus::Unreserved; // still no collective or payload posted
            }
            counts_[(size_t)p] = (int)n;
            if(n) {
                recv_caps_[(size_t)p] = reply_capacity[(size_t)p];
                recv_ptrs_[(size_t)p] = recv_wire_[(size_t)p].data;
                send_ptrs_[(size_t)p] = queries[(size_t)p].data();
            }
        }
        int agreed = 0;
        core_.exchange_counts(counts_.data(), dt_count_exch, round_flags, &agreed);
        if(all_flags) {*all_flags = agreed;}
        if(agreed & MODE_D_STOP) {return BeginStatus::Stopped;} // no requests posted on ANY rank
        if(!core_.has_payload()) {
            // No MPI requests exist: legacy continue/destruction is safe.
            // finish() is also a successful no-op for a uniform caller close.
            no_payload_ready_ = true;
            return BeginStatus::Ready;
        }
        for(int p = 0; p < reserved_nt_; ++p) {
            if(p == ThisTask) {continue;}
            const int incoming = core_.recv_counts[(size_t)p];
            if(incoming < 0 || (size_t)incoming > max_peer_queries_) {
                fault("incoming queries exceed proved admission bound", p,
                      incoming < 0 ? 0u : (size_t)incoming, max_peer_queries_);
            }
        }
        core_.post_query_sends(send_ptrs_.data(), sizeof(TQuery));
        core_.post_reply_recvs_capacity(recv_ptrs_.data(), recv_caps_.data());
        active_ = true;
        return BeginStatus::Ready;
    }

    bool has_payload() const {return active_ && core_.has_payload();}
    bool live() const noexcept {return active_;}
    void assert_not_live(const char *what) const {
        if(active_) {fault(what, -1, 1, 0);}
    }
    const std::vector<int> &sent_counts() const {return core_.sent_counts;}
    const std::vector<int> &recv_counts() const {return core_.recv_counts;}
    const std::vector<int> &group_peers() const {return group_peers_;}
    const std::vector<QuerySpan> &group_queries() const {return group_queries_;}
    bool has_more_incoming_groups() const {return core_.has_more_incoming_groups();}

    /* Reuses the raw admitted window. Whole peers, ascending rank; each query
     * remains in its source order. Query spans expire at the NEXT next_group. */
    bool next_group(double *dt_query_recv_wait = nullptr) {
        if(!active_ || have_group_) {fault("next group before previous owner reply", -1, 1, 0);}
        group_queries_.clear();
        const size_t budget = std::min(query_window_bytes_, owner_limit_);
        if(!core_.select_group(budget, sizeof(TQuery), scalar_wire_per_query_, group_peers_)) {return false;}
        group_queries_.resize(group_peers_.size()); // metadata capacity reserved for NTask
        size_t off = 0;
        for(size_t k = 0; k < group_peers_.size(); ++k) {
            const size_t count = (size_t)core_.recv_counts[(size_t)group_peers_[k]];
            const size_t bytes = count * sizeof(TQuery);
            if(bytes > query_window_bytes_ - off) {fault("selected group exceeds query window", group_peers_[k], bytes, query_window_bytes_ - off);}
            group_dst_[k] = query_window_.data + off;
            group_queries_[k] = {query_window_.data + off, count};
            off += bytes;
        }
        core_.receive_group(group_peers_, group_dst_.data(), sizeof(TQuery), dt_query_recv_wait);
        have_group_ = true; prepared_ = false;
        return true;
    }

    /* Call BEFORE native submission. A too-large entry plan returns false with
     * this group's queries preserved: choose scalar fallback and retry HERE.
     * Never replay an already-enqueued numerical group after refusal. Owner
     * progress waits only on PREVIOUS reply sends, never on its own entry replies. */
    bool prepare_group_replies(const size_t *capacity, size_t peers) {
        if(!active_ || !have_group_ || prepared_) {fault("invalid ready-group preparation", -1, peers, group_peers_.size());}
        if(!capacity || peers != group_peers_.size()) {return false;}
        size_t total = 0;
        for(size_t k = 0; k < peers; ++k) {
            if(capacity[k] > (size_t)INT_MAX || capacity[k] > owner_limit_ - total) {return false;}
            total += capacity[k];
        }
        if(total > owner_limit_ - arena_used_) {drain_owner_sends(); arena_used_ = 0;}
        for(size_t k = 0; k < peers; ++k) {
            group_offsets_[k] = arena_used_; group_caps_[k] = capacity[k];
            group_src_[k] = owner_ready_.data + arena_used_;
            arena_used_ += capacity[k];
        }
        prepared_ = true;
        return true;
    }
    ByteSpan reply_buffer(size_t k) {
        if(!prepared_ || k >= group_peers_.size()) {fault("reply buffer outside prepared group", -1, k, group_peers_.size());}
        return {owner_ready_.data + group_offsets_[k], group_caps_[k]};
    }

    /* Exactly one packet per peer. All complete packet bytes must already be in
     * reply_buffer(k), independent of this rank's own incoming reply payloads. */
    int send_group_replies(const size_t *used, size_t peers) {
        if(!active_ || !have_group_ || !prepared_ || !used || peers != group_peers_.size()) {
            fault("sized send without prepared packet group", -1, peers, group_peers_.size());
        }
        for(size_t k = 0; k < peers; ++k) {
            if(used[k] > group_caps_[k]) {fault("packet exceeds prepared span", group_peers_[k], used[k], group_caps_[k]);}
        }
        int ticket = core_.send_group_replies_sized(group_peers_, group_src_.data(), used,
                                                   group_caps_.data(), owner_limit_);
        if(ticket < 0) {
            drain_owner_sends(); // retain and retry SAME ready packet, no numerical replay
            ticket = core_.send_group_replies_sized(group_peers_, group_src_.data(), used,
                                                    group_caps_.data(), owner_limit_);
            if(ticket < 0) {fault("ready group exceeds admitted send hold", -1, peers, owner_limit_);}
        }
        tickets_.push_back(ticket); // <= one group per peer; NTask slots reserved
        ++groups_sent_;
        prepared_ = have_group_ = false;
        return ticket;
    }
    void wait_group_replies(int ticket) {
        if(!active_ || ticket < 0 || ticket >= groups_sent_) {fault("invalid sized-send ticket", -1, ticket < 0 ? 0u : (size_t)ticket, (size_t)groups_sent_);}
        core_.wait_group_replies(ticket);
    }
    void progress() {if(active_) {core_.progress();}}
    bool has_outstanding() const {return active_ && core_.has_outstanding();}
    bool has_outstanding_reply_sends() const {return active_ && core_.has_outstanding_reply_sends();}

    /* Caller has answered ALL owner groups before waiting for its own replies.
     * Received bytes stay owned and unchanged until the next begin/destruction. */
    bool finish(double *dt_reply_finish_wait = nullptr) {
        if(no_payload_ready_) {no_payload_ready_ = false; return true;}
        if(!active_) {return false;}
        if(have_group_ || prepared_ || core_.has_more_incoming_groups()) {
            fault("finish before all owner replies", -1, 1, 0);
        }
        core_.finish_capacity(actual_.data(), dt_reply_finish_wait);
        active_ = false; tickets_.clear(); arena_used_ = 0;
        return true;
    }
    const unsigned char *reply_data(int peer) const {return recv_wire_[(size_t)peer].data;}
    const std::vector<size_t> &actual_reply_bytes() const {return actual_;}
    size_t retained_payload_bytes() const {
        size_t total = query_window_.capacity;
        const auto add = [&](size_t n) {total = n > std::numeric_limits<size_t>::max() - total ? std::numeric_limits<size_t>::max() : total + n;};
        add(owner_ready_.capacity);
        for(const auto &b : recv_wire_) {add(b.capacity);}
        return total; // core/vector metadata is charged separately by caller admission
    }
    void release_storage() {
        if(active_) {return;}
        query_window_.release();
        owner_ready_.release();
        std::vector<RawBytes>().swap(recv_wire_);
        std::vector<int>().swap(counts_);
        std::vector<int>().swap(group_peers_);
        std::vector<int>().swap(tickets_);
        std::vector<size_t>().swap(recv_caps_);
        std::vector<size_t>().swap(actual_);
        std::vector<size_t>().swap(group_caps_);
        std::vector<size_t>().swap(group_offsets_);
        std::vector<const void *>().swap(send_ptrs_);
        std::vector<const void *>().swap(group_src_);
        std::vector<void *>().swap(recv_ptrs_);
        std::vector<void *>().swap(group_dst_);
        std::vector<QuerySpan>().swap(group_queries_);
        core_.release_storage();
        reserved_nt_ = base_reserved_nt_ = groups_sent_ = 0;
        max_peer_queries_ = query_window_bytes_ = scalar_wire_per_query_ = 0;
        owner_limit_ = arena_used_ = 0;
        have_group_ = prepared_ = no_payload_ready_ = false;
    }
private:
    static void fault(const char *what, int peer, size_t have, size_t bound) {
        bounded_peer_exchange_capacity_protocol_fault(what, peer, have, bound);
    }
    void drain_owner_sends() {
        for(const int ticket : tickets_) {core_.wait_group_replies(ticket);}
        tickets_.clear();
    }
    BoundedPeerExchangeCore core_;
    int reserved_nt_ = 0, base_reserved_nt_ = 0, groups_sent_ = 0;
    bool active_ = false, have_group_ = false, prepared_ = false, no_payload_ready_ = false;
    size_t max_peer_queries_ = 0, query_window_bytes_ = 0, scalar_wire_per_query_ = 0;
    size_t owner_limit_ = 0, arena_used_ = 0;
    RawBytes query_window_, owner_ready_;
    std::vector<RawBytes> recv_wire_;
    std::vector<int> counts_, group_peers_, tickets_;
    std::vector<size_t> recv_caps_, actual_, group_caps_, group_offsets_;
    std::vector<const void *> send_ptrs_, group_src_;
    std::vector<void *> recv_ptrs_, group_dst_;
    std::vector<QuerySpan> group_queries_;
};

#endif /* MODE_B_P2P_TRANSPORT_H */
