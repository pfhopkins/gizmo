/* mesh/mode_b_p2p_transport.cc
 *
 * The query/reply round protocol (BoundedPeerExchangeCore). Payload storage is
 * always the caller's; this file only counts, posts and waits.
 */

#include "mode_b_p2p_transport.h"
#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstring>
#include <new>
#include <limits>

#include "../system/tags.h"

void gizmo_fatal_hard_exit_reviewed(int code, const char *msg,
                                    const char *file, int line, const char *func);

/* MPI counts are int. A payload that does not fit is a protocol failure, never a
 * truncation: every caller bounds its round by the communication chunk, far below this. */
static int payload_bytes_as_int(long long count, size_t elem_bytes, int peer)
{
    const long long nbytes = count * (long long) elem_bytes;
    if(count < 0 || nbytes > (long long) INT_MAX) {
        fprintf(stderr, "[neighbour exchange ABORT rank=%d] %lld payloads of %zu bytes for peer %d "
                "exceed one MPI message. Protocol broken.\n", ThisTask, count, elem_bytes, peer);
        fflush(stderr);
        gizmo_fatal_hard_exit_reviewed(90002003,
            "REVIEWED_HARD_MID_PROTOCOL: neighbour exchange payload exceeds one MPI message",
            __FILE__, __LINE__, __FUNCTION__);
    }
    return (int) nbytes;
}

void bounded_peer_exchange_reply_count_mismatch(int peer, size_t have, int want)
{
    fprintf(stderr, "[mode_b ABORT rank=%d] send_group_replies: %zu replies "
            "for peer %d, expected %d. Caller bug.\n", ThisTask, have, peer, want);
    fflush(stderr);
    gizmo_fatal_hard_exit_reviewed(90002003,
        "REVIEWED_HARD_MID_PROTOCOL: mode_b transport group reply-count mismatch",
        __FILE__, __LINE__, __FUNCTION__);
}

/* Capacity API misuse/corruption after a round commits is a protocol fault,
 * never a local fallback with unmatched receives. */
static void mode_b_capacity_broken(const char *what, int peer, size_t have, size_t bound)
{
    fprintf(stderr, "[mode_b ABORT rank=%d] %s (peer=%d have=%zu bound=%zu).\n",
            ThisTask, what, peer, have, bound);
    fflush(stderr);
    gizmo_fatal_hard_exit_reviewed(90002003,
        "REVIEWED_HARD_MID_PROTOCOL: mode_b capacity reply contract",
        __FILE__, __LINE__, __FUNCTION__);
}

void bounded_peer_exchange_capacity_protocol_fault(const char *what, int peer,
                                                   size_t have, size_t bound)
{
    mode_b_capacity_broken(what, peer, have, bound); // existing reviewed policy only
}

int BoundedPeerExchangeCore::reserve(int ntask)
{
    /* Per round: at most one query send, reply receive, group receive and reply send per peer;
     * a group holds at least one peer, so there are at most ntask groups. */
    const size_t n = (size_t) (ntask > 0 ? ntask : 1);
    try {
        sent_counts.reserve(n); recv_counts.reserve(n);
        send_pairs.reserve(2 * n); recv_pairs.reserve(2 * n);
        reqs_query_send.reserve(n); reqs_reply_recv.reserve(n);
        reply_recv_peer.reserve(n); reply_recv_status.reserve(n); reqs_group_query.reserve(n);
        reqs_reply_send.reserve(n); reply_send_group_start.reserve(n);
    } catch(const std::bad_alloc &) {return 1;}
    return 0;
}

int BoundedPeerExchangeCore::reserve_capacity(int ntask)
{
    if(reserve(ntask) != 0) {return 1;}
    const size_t n = (size_t)(ntask > 0 ? ntask : 1);
    try {
        reply_capacity_bytes.reserve(n);
        capacity_reply_group_bytes.reserve(n);
        capacity_reply_sent.reserve(n);
    } catch(const std::bad_alloc &) {return 1;}
    return 0;
}

void BoundedPeerExchangeCore::release_storage()
{
    std::vector<int>().swap(sent_counts); std::vector<int>().swap(recv_counts);
    std::vector<int>().swap(send_pairs); std::vector<int>().swap(recv_pairs);
    std::vector<MPI_Request>().swap(reqs_query_send);
    std::vector<MPI_Request>().swap(reqs_reply_recv); std::vector<int>().swap(reply_recv_peer);
    std::vector<MPI_Status>().swap(reply_recv_status); std::vector<MPI_Request>().swap(reqs_group_query);
    std::vector<MPI_Request>().swap(reqs_reply_send); std::vector<int>().swap(reply_send_group_start);
    std::vector<size_t>().swap(reply_capacity_bytes);
    std::vector<size_t>().swap(capacity_reply_group_bytes);
    std::vector<unsigned char>().swap(capacity_reply_sent);
    capacity_held_send_bytes = 0;
    capacity_reply_mode = false;
    query_sends_done = reply_sends_done = true;
}

void BoundedPeerExchangeCore::exchange_counts(const int *counts_to_peer, double *dt_count_exch,
                                              int round_flags, int *all_round_flags)
{
    const int nt = NTask;
    /* reserve() is normally called at admission.  resize() retains the exact NTask
     * shape and fill() makes the self/unused entries deterministic on every round. */
    sent_counts.resize(nt);
    recv_counts.resize(nt);
    reqs_query_send.clear();
    reqs_reply_recv.clear();
    reply_recv_peer.clear();
    reqs_reply_send.clear();
    reply_send_group_start.clear();
    reply_capacity_bytes.clear();
    capacity_reply_group_bytes.clear();
    capacity_reply_sent.clear();
    capacity_held_send_bytes = 0;
    capacity_reply_mode = false;
    has_payload_ = false;
    reply_recvs_done = false;
    query_sends_done = reply_sends_done = true;
    next_peer = 0;
    if(nt <= 1) {
        if(nt == 1) {sent_counts[0] = recv_counts[0] = 0;}
        if(all_round_flags) {*all_round_flags = round_flags;}
        return;
    }

    for(int p = 0; p < nt; p++) {
        sent_counts[p] = (p == ThisTask) ? 0 : counts_to_peer[p];
    }
    /* one collective, rather than a message to and from every rank; this rank's own count entry is zero both ways */
    const double t0 = dt_count_exch ? MPI_Wtime() : 0.0;
    if(all_round_flags) {
        const size_t n2 = (size_t) 2 * (size_t) nt;
        send_pairs.resize(n2);
        recv_pairs.resize(n2);
        for(int p = 0; p < nt; p++) {
            send_pairs[(size_t) 2 * (size_t) p]     = sent_counts[p];
            send_pairs[(size_t) 2 * (size_t) p + 1] = round_flags;
        }
        MPI_Alltoall(send_pairs.data(), 2, MPI_INT, recv_pairs.data(), 2, MPI_INT, MPI_COMM_WORLD);
        int flags = 0;
        for(int p = 0; p < nt; p++) {
            recv_counts[p] = recv_pairs[(size_t) 2 * (size_t) p];
            flags |= recv_pairs[(size_t) 2 * (size_t) p + 1];
            has_payload_ |= (sent_counts[p] > 0 || recv_counts[p] > 0);
        }
        *all_round_flags = flags;
    } else {
        MPI_Alltoall(sent_counts.data(), 1, MPI_INT, recv_counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
        for(int p = 0; p < nt; ++p) {has_payload_ |= (sent_counts[p] > 0 || recv_counts[p] > 0);}
    }
    if(dt_count_exch) {*dt_count_exch += MPI_Wtime() - t0;}
}

void BoundedPeerExchangeCore::post_query_sends(const void *const *query_to_peer, size_t query_bytes)
{
    for(int p = 0; p < NTask; p++) {
        if(p == ThisTask || sent_counts[p] <= 0) continue;
        const int nbytes = payload_bytes_as_int(sent_counts[p], query_bytes, p);
        MPI_Request rq;
        MPI_Isend(query_to_peer[p], nbytes, MPI_BYTE, p, TAG_MODE_B_QUERY_PAYLOAD, MPI_COMM_WORLD, &rq);
        reqs_query_send.push_back(rq);
        query_sends_done = false;
    }
}

void BoundedPeerExchangeCore::post_reply_recvs(void *const *reply_from_peer, size_t reply_bytes)
{
    for(int p = 0; p < NTask; p++) {
        if(p == ThisTask || sent_counts[p] <= 0) continue;
        const int nbytes = payload_bytes_as_int(sent_counts[p], reply_bytes, p);
        MPI_Request rq;
        MPI_Irecv(reply_from_peer[p], nbytes, MPI_BYTE, p, TAG_MODE_B_REPLY_PAYLOAD, MPI_COMM_WORLD, &rq);
        reqs_reply_recv.push_back(rq);
        reply_recv_peer.push_back(p);
    }
}

void BoundedPeerExchangeCore::post_reply_recvs_capacity(void *const *dst, const size_t *cap)
{
    const size_t nt = (size_t)NTask;
    if(capacity_reply_mode || !reqs_reply_recv.empty() || reply_capacity_bytes.capacity() < nt ||
       reqs_reply_recv.capacity() < nt || reply_recv_peer.capacity() < nt || reply_recv_status.capacity() < nt ||
       !cap || !dst) {
        mode_b_capacity_broken("unreserved or repeated capacity receives", -1, nt, reply_capacity_bytes.capacity());
    }
    /* Validate ALL promises before posting the first dependent operation. */
    for(int p = 0; p < NTask; ++p) {
        if(p == ThisTask || sent_counts[p] <= 0) {continue;}
        if(cap[p] > (size_t)INT_MAX || (cap[p] && !dst[p])) {
            mode_b_capacity_broken("invalid receive capacity/backing", p, cap[p], (size_t)INT_MAX);
        }
    }
    reply_capacity_bytes.resize(nt); /* reserve_capacity() guarantees no allocation */
    std::fill(reply_capacity_bytes.begin(), reply_capacity_bytes.end(), 0);
    capacity_reply_mode = true;
    for(int p = 0; p < NTask; ++p) {
        if(p == ThisTask || sent_counts[p] <= 0) {continue;}
        reply_capacity_bytes[p] = cap[p];
        MPI_Request rq;
        const int status = MPI_Irecv(dst[p], (int)cap[p], MPI_BYTE, p, TAG_MODE_B_REPLY_PAYLOAD, MPI_COMM_WORLD, &rq);
        if(status != MPI_SUCCESS) {mode_b_capacity_broken("capacity receive post failed", p, (size_t)status, 0);}
        reqs_reply_recv.push_back(rq);
        reply_recv_peer.push_back(p);
    }
}

bool BoundedPeerExchangeCore::select_group(size_t budget_bytes, size_t query_bytes, size_t reply_bytes,
                                           std::vector<int>& group_peers)
{
    group_peers.clear();
    size_t group_bytes = 0;
    while(next_peer < NTask) {
        const int p = next_peer;
        if(p == ThisTask || recv_counts[p] <= 0) {next_peer++; continue;}
        const size_t peer_bytes = (size_t) recv_counts[p] * (query_bytes + reply_bytes);
        if(!group_peers.empty() && group_bytes + peer_bytes > budget_bytes) break;
        group_peers.push_back(p);
        group_bytes += peer_bytes;
        next_peer++;
    }
    return !group_peers.empty();
}

bool BoundedPeerExchangeCore::has_more_incoming_groups() const
{
    for(int peer = next_peer; peer < NTask; ++peer) {
        if(peer != ThisTask && recv_counts[peer] > 0) {return true;}
    }
    return false;
}

void BoundedPeerExchangeCore::receive_group(const std::vector<int>& group_peers, void *const *dst,
                                            size_t query_bytes, double *dt_query_recv_wait)
{
    reqs_group_query.clear();
    for(size_t i = 0; i < group_peers.size(); i++) {
        const int p = group_peers[i];
        const int nbytes = payload_bytes_as_int(recv_counts[p], query_bytes, p);
        MPI_Request rq;
        MPI_Irecv(dst[i], nbytes, MPI_BYTE, p, TAG_MODE_B_QUERY_PAYLOAD, MPI_COMM_WORLD, &rq);
        reqs_group_query.push_back(rq);
    }
    const double t0 = dt_query_recv_wait ? MPI_Wtime() : 0.0;
    MPI_Waitall((int) reqs_group_query.size(), reqs_group_query.data(), MPI_STATUSES_IGNORE);
    if(dt_query_recv_wait) {*dt_query_recv_wait += MPI_Wtime() - t0;}
}

int BoundedPeerExchangeCore::send_group_replies(const std::vector<int>& group_peers, const void *const *src,
                                                size_t reply_bytes)
{
    const int ticket = (int) reply_send_group_start.size();
    reply_send_group_start.push_back((int) reqs_reply_send.size());
    for(size_t i = 0; i < group_peers.size(); i++) {
        const int p = group_peers[i];
        if(recv_counts[p] <= 0) continue;
        const int nbytes = payload_bytes_as_int(recv_counts[p], reply_bytes, p);
        MPI_Request rq;
        MPI_Isend(src[i], nbytes, MPI_BYTE, p, TAG_MODE_B_REPLY_PAYLOAD, MPI_COMM_WORLD, &rq);
        reqs_reply_send.push_back(rq);
        reply_sends_done = false;
    }
    return ticket;
}

int BoundedPeerExchangeCore::send_group_replies_sized(
    const std::vector<int>& peers, const void *const *src, const size_t *used,
    const size_t *advertised, size_t held_limit)
{
    const size_t nt = (size_t)NTask;
    if(!capacity_reply_mode || !src || !used || !advertised || peers.size() > nt ||
       capacity_reply_sent.capacity() < nt || capacity_reply_group_bytes.capacity() < nt ||
       reply_send_group_start.size() >= reply_send_group_start.capacity() ||
       reply_send_group_start.size() >= capacity_reply_group_bytes.capacity()) {
        mode_b_capacity_broken("unreserved sized reply metadata", -1, peers.size(), nt);
    }
    size_t total = 0, messages = 0;
    for(size_t k = 0; k < peers.size(); ++k) {
        const int p = peers[k];
        if(p < 0 || p >= NTask || p == ThisTask || recv_counts[p] <= 0) {
            mode_b_capacity_broken("sized reply for unqueried peer", p, k, peers.size());
        }
        if(advertised[k] > (size_t)INT_MAX || used[k] > advertised[k] || (used[k] && !src[k])) {
            mode_b_capacity_broken("sized reply exceeds advertised backing", p, used[k], advertised[k]);
        }
        if(used[k] > std::numeric_limits<size_t>::max() - total) {
            mode_b_capacity_broken("sized reply byte sum overflow", p, used[k], total);
        }
        total += used[k];
        ++messages;
    }
    if(total > held_limit || capacity_held_send_bytes > held_limit - total) {return -1;}
    if(reqs_reply_send.size() > reqs_reply_send.capacity() ||
       messages > reqs_reply_send.capacity() - reqs_reply_send.size()) {
        mode_b_capacity_broken("unreserved sized send requests", -1, messages, reqs_reply_send.capacity());
    }
    if(capacity_reply_sent.empty()) {capacity_reply_sent.resize(nt, 0);}
    /* Original select_group yields each peer once; reject any extra message. */
    for(const int p : peers) {
        if(capacity_reply_sent[p]) {mode_b_capacity_broken("duplicate sized reply peer", p, 1, 0);}
        capacity_reply_sent[p] = 1;
    }
    const int ticket = (int)reply_send_group_start.size();
    reply_send_group_start.push_back((int)reqs_reply_send.size());
    capacity_reply_group_bytes.resize((size_t)ticket + 1u, 0);
    capacity_reply_group_bytes[ticket] = total;
    capacity_held_send_bytes += total;
    for(size_t k = 0; k < peers.size(); ++k) {
        MPI_Request rq;
        const int status = MPI_Isend(src[k], (int)used[k], MPI_BYTE, peers[k], TAG_MODE_B_REPLY_PAYLOAD, MPI_COMM_WORLD, &rq);
        if(status != MPI_SUCCESS) {mode_b_capacity_broken("sized send post failed", peers[k], (size_t)status, 0);}
        reqs_reply_send.push_back(rq);
        reply_sends_done = false;
    }
    return ticket;
}

void BoundedPeerExchangeCore::wait_group_replies(int ticket)
{
    const int first = reply_send_group_start[ticket];
    const int last  = (ticket + 1 < (int) reply_send_group_start.size()) ? reply_send_group_start[ticket + 1]
                                                                         : (int) reqs_reply_send.size();
    /* Completed requests become MPI_REQUEST_NULL, which finish()'s Waitall passes over. */
    const int status = MPI_Waitall(last - first, reqs_reply_send.data() + first, MPI_STATUSES_IGNORE);
    if(capacity_reply_mode && status != MPI_SUCCESS) {mode_b_capacity_broken("reply group drain failed", -1, 0, 0);}
    reply_sends_done = std::all_of(reqs_reply_send.begin(), reqs_reply_send.end(),
                                  [](MPI_Request r) {return r == MPI_REQUEST_NULL;});
    if((size_t)ticket < capacity_reply_group_bytes.size()) {
        capacity_held_send_bytes -= capacity_reply_group_bytes[ticket];
        capacity_reply_group_bytes[ticket] = 0; /* repeat wait never double-retires */
    }
}

void BoundedPeerExchangeCore::progress()
{
    int flag = 0;
    if(!query_sends_done && !reqs_query_send.empty()) {
        const int status = MPI_Testall((int) reqs_query_send.size(), reqs_query_send.data(), &flag, MPI_STATUSES_IGNORE);
        if(capacity_reply_mode && status != MPI_SUCCESS) {mode_b_capacity_broken("query progress failed", -1, 0, 0);}
        if(status == MPI_SUCCESS && flag) {query_sends_done = true;}
    }
    if(!reply_sends_done && !reqs_reply_send.empty()) {
        const int status = MPI_Testall((int) reqs_reply_send.size(), reqs_reply_send.data(), &flag, MPI_STATUSES_IGNORE);
        if(capacity_reply_mode && status != MPI_SUCCESS) {mode_b_capacity_broken("reply send progress failed", -1, 0, 0);}
        if(status == MPI_SUCCESS && flag) {reply_sends_done = true;}
    }
    if(!reply_recvs_done && !reqs_reply_recv.empty()) {
        reply_recv_status.resize(reqs_reply_recv.size());
        const int status = MPI_Testall((int) reqs_reply_recv.size(), reqs_reply_recv.data(), &flag, reply_recv_status.data());
        if(capacity_reply_mode && status != MPI_SUCCESS) {mode_b_capacity_broken("reply receive progress failed", -1, 0, 0);}
        if(flag) {reply_recvs_done = true;}
    }
}

void BoundedPeerExchangeCore::drain_reply_requests(double *dt_reply_finish_wait)
{
    const double t0 = dt_reply_finish_wait ? MPI_Wtime() : 0.0;
    const int query_status = MPI_Waitall((int) reqs_query_send.size(), reqs_query_send.data(), MPI_STATUSES_IGNORE);
    if(capacity_reply_mode && query_status != MPI_SUCCESS) {mode_b_capacity_broken("query drain failed", -1, 0, 0);}
    query_sends_done = true;
    /* Reply sends still in flight: waiting them here lets their completion overlap the
     * reply-recv wait below instead of blocking per group. */
    const int send_status = MPI_Waitall((int) reqs_reply_send.size(), reqs_reply_send.data(), MPI_STATUSES_IGNORE);
    if(capacity_reply_mode && send_status != MPI_SUCCESS) {mode_b_capacity_broken("reply send drain failed", -1, 0, 0);}
    reply_sends_done = true;
    if(!reply_recvs_done) {
        reply_recv_status.resize(reqs_reply_recv.size());
        const int recv_status = MPI_Waitall((int) reqs_reply_recv.size(), reqs_reply_recv.data(), reply_recv_status.data());
        if(capacity_reply_mode && recv_status != MPI_SUCCESS) {mode_b_capacity_broken("reply receive drain failed", -1, 0, 0);}
    } else if(reqs_reply_recv.empty()) {
        reply_recv_status.clear();
    }
    if(dt_reply_finish_wait) {*dt_reply_finish_wait += MPI_Wtime() - t0;}
}

void BoundedPeerExchangeCore::finish(size_t reply_bytes, double *dt_reply_finish_wait)
{
    if(capacity_reply_mode) {mode_b_capacity_broken("fixed finish used for capacity receives", -1, 1, 0);}
    drain_reply_requests(dt_reply_finish_wait);
    for(size_t i = 0; i < reply_recv_status.size(); i++) {
        int got_bytes = 0;
        MPI_Get_count(&reply_recv_status[i], MPI_BYTE, &got_bytes);
        const int p = reply_recv_peer[i];
        const long long want_bytes = (long long) sent_counts[p] * (long long) reply_bytes;
        if((long long) got_bytes != want_bytes) {
            fprintf(stderr, "[mode_b ABORT rank=%d] reply payload from peer %d is "
                    "%d bytes, expected %lld (%d replies x %zu B). Protocol broken.\n",
                    ThisTask, p, got_bytes, want_bytes, sent_counts[p], reply_bytes);
            fflush(stderr);
            gizmo_fatal_hard_exit_reviewed(90002003,
                "REVIEWED_HARD_MID_PROTOCOL: mode_b transport reply-size mismatch",
                __FILE__, __LINE__, __FUNCTION__);
        }
    }
    clear_reply_requests();
}

void BoundedPeerExchangeCore::finish_capacity(size_t *actual_bytes, double *dt_reply_finish_wait)
{
    if(!capacity_reply_mode || !actual_bytes) {
        mode_b_capacity_broken("capacity finish without receive mode/output", -1, 0, 1);
    }
    std::fill(actual_bytes, actual_bytes + NTask, 0);
    drain_reply_requests(dt_reply_finish_wait);
    for(size_t i = 0; i < reply_recv_status.size(); ++i) {
        int got = 0;
        const int p = reply_recv_peer[i];
        if(MPI_Get_count(&reply_recv_status[i], MPI_BYTE, &got) != MPI_SUCCESS ||
           got < 0 || (size_t)got > reply_capacity_bytes[p]) {
            mode_b_capacity_broken("reply status exceeds preposted capacity", p,
                                   got < 0 ? 0u : (size_t)got, reply_capacity_bytes[p]);
        }
        actual_bytes[p] = (size_t)got;
    }
    clear_reply_requests();
}

void BoundedPeerExchangeCore::clear_reply_requests()
{
    reqs_query_send.clear();
    reqs_reply_recv.clear();
    reply_recv_peer.clear();
    reqs_reply_send.clear();
    reply_send_group_start.clear();
    reply_recvs_done = false;
    query_sends_done = reply_sends_done = true;
    reply_capacity_bytes.clear();
    capacity_reply_group_bytes.clear();
    capacity_reply_sent.clear();
    capacity_held_send_bytes = 0;
    capacity_reply_mode = false;
}

static void mode_d_stream_broken(const char *what, int peer, long long a, long long b);

/* Host-only control for fixed-record windows. The proportional pass keeps a
 * large stream from taking an entire window from smaller peers. Spend the
 * integer remainder greedily, in rank order, on whole records. */
static void gizmo_peer_window_fill(const int *pending, int *granted, int peers, int capacity)
{
    long long total = 0;
    for(int p = 0; p < peers; ++p) {total += pending[p];}
    if(total <= capacity) {
        std::copy_n(pending, peers, granted);
        return;
    }
    int spare = capacity;
    for(int p = 0; p < peers; ++p) {
        granted[p] = (int)((long long)capacity * pending[p] / total);
        spare -= granted[p];
    }
    for(int p = 0; p < peers && spare; ++p) {
        const int extra = std::min(spare, pending[p] - granted[p]);
        granted[p] += extra;
        spare -= extra;
    }
}

/* Each sender offers at most one window and each receiver accepts at most one.
 * Every nonempty offer set makes progress with positive receive capacities.
 * The accepted counts give both ends identical message boundaries. */
PeerWindowStep gizmo_peer_window_step(int peers, int send_capacity, int recv_capacity,
                                      int *pending, int *offered, int *send, int *recv, bool stop)
{
    /* A 64 MiB window cannot hold 2^30 records. The spare bit broadcasts
     * unoffered and rejected work in the two count exchanges themselves. */
    constexpr int more_bit = 1 << 30;
    gizmo_peer_window_fill(pending, send, peers, send_capacity);
    bool more = false;
    for(int p = 0; p < peers; ++p) {more |= pending[p] != send[p];}
    for(int p = 0; p < peers; ++p) {send[p] = stop ? -1 : (send[p] | (more ? more_bit : 0));}
    MPI_Alltoall(send, 1, MPI_INT, offered, 1, MPI_INT, MPI_COMM_WORLD);
    for(int p = 0; p < peers; ++p) {
        if(offered[p] < 0) {return PeerWindowStep::Stopped;}
        more |= (offered[p] & more_bit) != 0;
        offered[p] &= ~more_bit;
    }
    gizmo_peer_window_fill(offered, recv, peers, recv_capacity);
    bool rejected = false;
    for(int p = 0; p < peers; ++p) {rejected |= recv[p] != offered[p];}
    if(rejected) {
        for(int p = 0; p < peers; ++p) {recv[p] |= more_bit;}
    }
    MPI_Alltoall(recv, 1, MPI_INT, send, 1, MPI_INT, MPI_COMM_WORLD);
    for(int p = 0; p < peers; ++p) {
        more |= (send[p] & more_bit) != 0;
        send[p] &= ~more_bit;
        recv[p] &= ~more_bit;
        pending[p] -= send[p];
    }
    return more ? PeerWindowStep::More : PeerWindowStep::Done;
}

bool ModeDWindowExchange::reserve(int ntask, MPI_Comm node_comm)
{
    if(core.reserve(ntask)) {return false;}
    try {
        pending.resize(ntask); offers.resize(ntask);
        send_slice.resize(ntask); recv_slice.resize(ntask);
        outgoing.reserve(ntask); incoming.reserve(ntask);
        requests.reserve(2 * (size_t) ntask); statuses.reserve(2 * (size_t) ntask);
        if((int) same_node_peer.size() != ntask || cached_node_comm_ != node_comm) {
            same_node_peer.assign(ntask, 0u);
            bool translated = true;
            if(ntask > 1 && node_comm != MPI_COMM_NULL) {
                int node_size = 1;
                if(MPI_Comm_size(node_comm, &node_size) != MPI_SUCCESS) {
                    translated = false;
                } else if(node_size > 1) {
                    translated = false;
                    MPI_Group world_grp = MPI_GROUP_NULL, node_grp = MPI_GROUP_NULL;
                    if(MPI_Comm_group(MPI_COMM_WORLD, &world_grp) == MPI_SUCCESS &&
                       MPI_Comm_group(node_comm, &node_grp) == MPI_SUCCESS) {
                        std::vector<int> world_ranks(ntask), node_ranks(ntask, MPI_UNDEFINED);
                        for(int p = 0; p < ntask; ++p) {world_ranks[p] = p;}
                        if(MPI_Group_translate_ranks(world_grp, ntask, world_ranks.data(),
                                                     node_grp, node_ranks.data()) == MPI_SUCCESS) {
                            for(int p = 0; p < ntask; ++p) {
                                if(p != ThisTask && node_ranks[p] != MPI_UNDEFINED) {
                                    same_node_peer[p] = 1u;
                                }
                            }
                            translated = true;
                        }
                    }
                    if(node_grp != MPI_GROUP_NULL) {MPI_Group_free(&node_grp);}
                    if(world_grp != MPI_GROUP_NULL) {MPI_Group_free(&world_grp);}
                }
            }
            cached_node_comm_ = translated ? node_comm : MPI_COMM_NULL;
        }
    } catch(const std::bad_alloc &) {return false;}
    return true;
}

void ModeDWindowExchange::build_slices(const int *send, const int *recv, bool sliced)
{
    outgoing.clear(); incoming.clear();
    sent = received = 0;
    pin_sent = pin_received = 0;
    for(int p = 0; p < NTask; ++p) {
        const int out = send[p], in = recv[p];
        const bool same_node = (p < (int) same_node_peer.size() && same_node_peer[p] != 0u);
        if(out) {
            const int first = sliced ? core.sent_counts[p] - pending[p] - out : 0;
            const int pin_off = same_node ? pin_sent : 0;
            outgoing.push_back({p, out, sent, first, pin_off, same_node});
            sent += out;
            if(same_node) {pin_sent += out;}
        }
        if(in) {
            const int pin_off = same_node ? pin_received : 0;
            incoming.push_back({p, in, received, 0, pin_off, same_node});
            received += in;
            if(same_node) {pin_received += in;}
        }
    }
}

int ModeDWindowExchange::begin(const int *counts, int capacity, int flags)
{
    core.exchange_counts(counts, nullptr, flags, &flags);
    if(flags & MODE_D_STOP) {return flags;}
    long long sent_total = 0, recv_total = 0;
    for(int p = 0; p < NTask; ++p) {
        sent_total += core.sent_counts[p];
        recv_total += core.recv_counts[p];
    }
    int overflow = std::max(sent_total, recv_total) > capacity, any = 0;
    MPI_Allreduce(&overflow, &any, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if(!any) {
        build_slices(core.sent_counts.data(), core.recv_counts.data(), false);
        return flags;
    }
    capacity_ = capacity;
    std::copy(core.sent_counts.begin(), core.sent_counts.end(), pending.begin());
    return next(flags);
}

int ModeDWindowExchange::next(int flags)
{
    const auto step = gizmo_peer_window_step(NTask, capacity_, capacity_, pending.data(), offers.data(),
                                             send_slice.data(), recv_slice.data(), (flags & MODE_D_STOP) != 0);
    if(step == PeerWindowStep::Stopped) {return flags | MODE_D_STOP;}
    build_slices(send_slice.data(), recv_slice.data(), true);
    return (flags & ~MODE_D_MORE_SLICES) | (step == PeerWindowStep::More ? MODE_D_MORE_SLICES : 0);
}

void ModeDWindowExchange::transfer(const void *send, void *recv, size_t record_bytes, bool replies, double *wait_s)
{
    post(send, recv, record_bytes, replies);
    wait(record_bytes, replies, wait_s);
}

void ModeDWindowExchange::post(const void *send, void *recv, size_t record_bytes, bool replies)
{
    post_hybrid(send, nullptr, recv, nullptr, record_bytes, replies);
}

void ModeDWindowExchange::post_hybrid(const void *dev_send, const void *pin_send, void *dev_recv, void *pin_recv,
                                      size_t record_bytes, bool replies)
{
    const auto &rx = replies ? outgoing : incoming;
    const auto &tx = replies ? incoming : outgoing;
    const int tag = replies ? TAG_MODE_D_REPLY_SEGMENT : TAG_MODE_D_QUERY_SEGMENT;
    requests.clear();
    completed_ = false;
    for(const Slice &s : rx) {
        requests.emplace_back();
        const bool use_pin = s.same_node && pin_recv != nullptr;
        char *dst = use_pin ? ((char *) pin_recv + (size_t) s.pin_offset * record_bytes)
                            : ((char *) dev_recv + (size_t) s.offset * record_bytes);
        MPI_Irecv(dst, payload_bytes_as_int(s.count, record_bytes, s.peer),
                  MPI_BYTE, s.peer, tag, MPI_COMM_WORLD, &requests.back());
    }
    for(const Slice &s : tx) {
        requests.emplace_back();
        const bool use_pin = s.same_node && pin_send != nullptr;
        const char *src = use_pin ? ((const char *) pin_send + (size_t) s.pin_offset * record_bytes)
                                  : ((const char *) dev_send + (size_t) s.offset * record_bytes);
        MPI_Isend(src, payload_bytes_as_int(s.count, record_bytes, s.peer),
                  MPI_BYTE, s.peer, tag, MPI_COMM_WORLD, &requests.back());
    }
    statuses.resize(requests.size());
}

bool ModeDWindowExchange::poll()
{
    if(requests.empty() || completed_) {return true;}
    int done = 0;
    MPI_Testall((int) requests.size(), requests.data(), &done, statuses.data());
    if(done) {completed_ = true;}
    return completed_;
}

void ModeDWindowExchange::wait(size_t record_bytes, bool replies, double *wait_s)
{
    const auto &rx = replies ? outgoing : incoming;
    if(requests.empty()) {return;}
    statuses.resize(requests.size());
    if(!completed_) {
        const double t0 = wait_s ? MPI_Wtime() : 0.0;
        MPI_Waitall((int) requests.size(), requests.data(), statuses.data());
        if(wait_s) {*wait_s += MPI_Wtime() - t0;}
        completed_ = true;
    }
    for(size_t i = 0; i < rx.size(); ++i) {
        int got = 0;
        MPI_Get_count(&statuses[i], MPI_BYTE, &got);
        const Slice &s = rx[i];
        const int expected = payload_bytes_as_int(s.count, record_bytes, s.peer);
        if(got != expected) {mode_d_stream_broken("fixed-window payload byte count differs", s.peer, got, expected);}
    }
}

/* ---------------------------------------------------------------------------------------------------------- */
/* ModeDSegmentStream (see the header). */

static void mode_d_stream_broken(const char *what, int peer, long long a, long long b)
{
    fprintf(stderr, "[Mode D exchange ABORT rank=%d] %s (peer %d: %lld vs %lld). Protocol broken.\n", ThisTask, what, peer, a, b);
    fflush(stderr);
    gizmo_fatal_hard_exit_reviewed(90002004, "REVIEWED_HARD_MID_PROTOCOL: Mode D segment stream", __FILE__, __LINE__, __FUNCTION__);
}

int ModeDSegmentStream::reserve(int ntask)
{
    const size_t n = (size_t) (ntask > 0 ? ntask : 1);
    if(core.reserve(ntask) != 0) {return 1;}
    try {
        next_query_from_.reserve(n); next_reply_from_.reserve(n);
        next_query_to_.reserve(n); next_reply_to_.reserve(n);
#if !defined(CRAY_MPICH_VERSION)
        receiving_query_from_.reserve(n); receiving_reply_from_.reserve(n);
#endif
    } catch(const std::bad_alloc &) {return 1;}
    return 0;
}

void ModeDSegmentStream::release_storage()
{
    core.release_storage();
    std::vector<int>().swap(next_query_from_); std::vector<int>().swap(next_reply_from_);
    std::vector<int>().swap(next_query_to_); std::vector<int>().swap(next_reply_to_);
#if !defined(CRAY_MPICH_VERSION)
    std::vector<int>().swap(receiving_query_from_); std::vector<int>().swap(receiving_reply_from_);
#endif
}

void ModeDSegmentStream::attach(char *const base[ROLES], size_t slot_bytes)
{
    for(int r = 0; r < ROLES; r++) {base_[r] = base[r];}
    slot_bytes_ = slot_bytes;
}

int ModeDSegmentStream::records_in_segment(int count, int index) const
{
    const long long left = (long long) count - (long long) index * segment_records_;
    return (int) ((left < segment_records_) ? left : segment_records_);
}
int ModeDSegmentStream::segments_to(int p) const
{
    const int c = core.sent_counts[p];
    return (c > 0) ? (c + segment_records_ - 1) / segment_records_ : 0;
}
int ModeDSegmentStream::segments_from(int p) const
{
    const int c = core.recv_counts[p];
    return (c > 0) ? (c + segment_records_ - 1) / segment_records_ : 0;
}

int ModeDSegmentStream::begin_round(int round, const int *counts_to_peer, int segment_records, size_t query_bytes, size_t reply_bytes,
                                    int flags, int *all_flags)
{
    for(int r = 0; r < ROLES; r++) {
        for(int k = 0; k < SLOTS; k++) {if(slots_[r][k].state != 0) {mode_d_stream_broken("a round opened with a slot still in use", ThisTask, r, k);}}
        expected_[r] = posted_[r] = taken_[r] = 0;
    }
    round_ = round; segment_records_ = segment_records; errors_ = 0;
    record_bytes_[QUERIES_OUT] = record_bytes_[QUERIES_IN] = query_bytes;
    record_bytes_[REPLIES_OUT] = record_bytes_[REPLIES_IN] = reply_bytes;
    core.exchange_counts(counts_to_peer, nullptr, flags, all_flags);
    if(*all_flags & MODE_D_STOP) {return 1;}
    const int nt = NTask;
    next_query_from_.resize(nt); next_reply_from_.resize(nt);
    next_query_to_.resize(nt); next_reply_to_.resize(nt);
    std::fill(next_query_from_.begin(), next_query_from_.end(), 0);
    std::fill(next_reply_from_.begin(), next_reply_from_.end(), 0);
    std::fill(next_query_to_.begin(), next_query_to_.end(), 0);
    std::fill(next_reply_to_.begin(), next_reply_to_.end(), 0);
#if !defined(CRAY_MPICH_VERSION)
    receiving_query_from_.resize(nt); receiving_reply_from_.resize(nt);
    std::fill(receiving_query_from_.begin(), receiving_query_from_.end(), 0);
    std::fill(receiving_reply_from_.begin(), receiving_reply_from_.end(), 0);
    probe_start_[0] = probe_start_[1] = (ThisTask + 1) % nt;
#endif
    int anomaly = 0;
    for(int p = 0; p < nt; p++) {
        if(p == ThisTask) {continue;}
        if(core.sent_counts[p] < 0 || core.recv_counts[p] < 0) {anomaly = 1;}
    }
    if(anomaly) {return 1;}
    for(int p = 0; p < nt; p++) {
        if(p == ThisTask) {continue;}
        expected_[QUERIES_OUT] += segments_to(p);   expected_[REPLIES_IN]  += segments_to(p);
        expected_[QUERIES_IN]  += segments_from(p); expected_[REPLIES_OUT] += segments_from(p);
    }
    post_receives(QUERIES_IN, expected_[QUERIES_IN]);
    post_receives(REPLIES_IN, expected_[REPLIES_IN]);
    return 0;
}

/* Post receives into free inbound slots.
 * On Cray MPICH (Slingshot-11 ofi/cxi), pre-post MPI_Irecv(MPI_ANY_SOURCE, tag)
 * because probing unposted inter-node rendezvous segments with MPI_Improbe +
 * MPI_Imrecv can spin indefinitely with arrived=0 after the sender completes
 * MPI_Isend.  Tags TAG_MODE_D_QUERY_SEGMENT / TAG_MODE_D_REPLY_SEGMENT (>= 300)
 * are private to ModeDSegmentStream.
 * On other MPI stacks, retain explicit-source MPI_Improbe + MPI_Imrecv in
 * rotation across peers that still owe a segment. */
void ModeDSegmentStream::post_receives(int role, int expected_total)
{
    const int tag = (role == QUERIES_IN) ? TAG_MODE_D_QUERY_SEGMENT : TAG_MODE_D_REPLY_SEGMENT;
#if defined(CRAY_MPICH_VERSION)
    for(int k = 0; k < SLOTS && posted_[role] < expected_total; k++) {
        Slot &s = slots_[role][k];
        if(s.state != 0) {continue;}
        MPI_Irecv(base_[role] + (size_t) k * slot_bytes_, (int) slot_bytes_, MPI_BYTE,
                  MPI_ANY_SOURCE, tag, MPI_COMM_WORLD, append_request(role, k));
        s.state = 1; posted_[role]++;
    }
#else
    std::vector<int> &received_from = (role == QUERIES_IN) ? receiving_query_from_ : receiving_reply_from_;
    int &next = (role == QUERIES_IN) ? probe_start_[0] : probe_start_[1];
    const int nt = NTask;
    int k = 0, visits = 0;
    for(int step = 0; step < nt && visits < SLOTS && posted_[role] < expected_total; step++) {
        while(k < SLOTS && slots_[role][k].state != 0) {k++;}
        if(k == SLOTS) {break;}   /* no free slot */
        const int p = next; next = (next + 1) % nt;
        if(p == ThisTask) {continue;}
        const int owed = (role == QUERIES_IN) ? segments_from(p) : segments_to(p);
        if(received_from[p] >= owed) {continue;}
        visits++;
        int arrived = 0; MPI_Message msg = MPI_MESSAGE_NULL; MPI_Status st;
        MPI_Improbe(p, tag, MPI_COMM_WORLD, &arrived, &msg, &st);
        if(!arrived) {continue;}
        Slot &s = slots_[role][k];
        MPI_Imrecv(base_[role] + (size_t) k * slot_bytes_, (int) slot_bytes_, MPI_BYTE, &msg, append_request(role, k));
        s.state = 1; posted_[role]++; received_from[p]++;
        next = p;   /* the same sender may have more waiting */
    }
#endif
}

MPI_Request *ModeDSegmentStream::append_request(int role, int slot)
{
    request_slots_[n_active_] = role * SLOTS + slot;
    return &requests_[n_active_++];
}

void ModeDSegmentStream::progress()
{
    if(n_active_ > 0) {
        int completed = 0, indices[MAX_REQUESTS];
        MPI_Status statuses[MAX_REQUESTS];
        if(MPI_Testsome(n_active_, requests_, &completed, indices, statuses) != MPI_SUCCESS ||
           completed == MPI_UNDEFINED) {
            mode_d_stream_broken("MPI_Testsome failed on the active request list", ThisTask, n_active_, completed);
        }
        for(int i = 0; i < completed; i++) {
            const int key = request_slots_[indices[i]], role = key / SLOTS;
            Slot &s = slots_[role][key % SLOTS];
            if(role == QUERIES_IN || role == REPLIES_IN) {
                s.state = 2; s.source = statuses[i].MPI_SOURCE;
                MPI_Get_count(&statuses[i], MPI_BYTE, &s.bytes);
            } else {
                s.state = 0;
            }
        }
        if(completed > 0) {
            int kept = 0;
            for(int i = 0; i < n_active_; i++) {
                if(requests_[i] == MPI_REQUEST_NULL) {continue;}
                requests_[kept] = requests_[i];
                request_slots_[kept++] = request_slots_[i];
            }
            n_active_ = kept;
        }
    }
    if(posted_[QUERIES_IN] < expected_[QUERIES_IN]) {post_receives(QUERIES_IN, expected_[QUERIES_IN]);}
    if(posted_[REPLIES_IN] < expected_[REPLIES_IN]) {post_receives(REPLIES_IN, expected_[REPLIES_IN]);}
}

int ModeDSegmentStream::free_slots(int role, int *out)
{
    int n = 0;
    for(int k = 0; k < SLOTS; k++) {if(slots_[role][k].state == 0) {out[n++] = k;}}
    return n;
}

static void mode_d_stream_send(char *slot_base, int round, int index, int records, int status, size_t record_bytes,
                               int dest, int tag, MPI_Request *req)
{
    ModeDSegmentHeader h; h.round = round; h.source = ThisTask; h.index = index; h.records = records; h.status = status;
    memcpy(slot_base, &h, sizeof(h));
    const size_t bytes = sizeof(ModeDSegmentHeader) + (size_t) records * record_bytes;
    MPI_Isend(slot_base, (int) bytes, MPI_BYTE, dest, tag, MPI_COMM_WORLD, req);
}

void ModeDSegmentStream::send_query_segment(int slot, int dest, int index, int records)
{
    Slot &s = slots_[QUERIES_OUT][slot];
    if(s.state != 0 || index != next_query_to_[dest] || records != records_in_segment(core.sent_counts[dest], index)) {
        mode_d_stream_broken("a query segment sent out of order, or of the wrong size", dest, index, next_query_to_[dest]);
    }
    mode_d_stream_send(base_[QUERIES_OUT] + (size_t) slot * slot_bytes_, round_, index, records, 0, record_bytes_[QUERIES_OUT],
                       dest, TAG_MODE_D_QUERY_SEGMENT, append_request(QUERIES_OUT, slot));
    s.state = 1; next_query_to_[dest]++; posted_[QUERIES_OUT]++;
}

void ModeDSegmentStream::send_reply_segment(int slot, int dest, int index, int records, int status)
{
    Slot &s = slots_[REPLIES_OUT][slot];
    if(s.state != 0 || index != next_reply_to_[dest] || records != records_in_segment(core.recv_counts[dest], index)) {
        mode_d_stream_broken("a reply segment sent out of order, or of the wrong size", dest, index, next_reply_to_[dest]);
    }
    mode_d_stream_send(base_[REPLIES_OUT] + (size_t) slot * slot_bytes_, round_, index, records, status, record_bytes_[REPLIES_OUT],
                       dest, TAG_MODE_D_REPLY_SEGMENT, append_request(REPLIES_OUT, slot));
    s.state = 1; next_reply_to_[dest]++; posted_[REPLIES_OUT]++;
}

/* Hand over the next segment of some sender, in that sender's order.  A completed segment is checked against what
 * its sender must send next: a length that is no header plus whole records is a broken protocol; a header that
 * disagrees is handed over as that sender's next segment, marked erroneous, so it is still answered once and the
 * exchange still drains; a segment ahead of its sender's next is held. */
bool ModeDSegmentStream::next_ready(int role, Segment &out)
{
    std::vector<int> &next_from = (role == QUERIES_IN) ? next_query_from_ : next_reply_from_;
    for(int k = 0; k < SLOTS; k++) {
        Slot &s = slots_[role][k];
        if(s.state != 2 || s.source < 0) {continue;}
        const long long body = (long long) s.bytes - (long long) sizeof(ModeDSegmentHeader);
        if(body <= 0 || body % (long long) record_bytes_[role] != 0 || body / (long long) record_bytes_[role] > segment_records_) {
            mode_d_stream_broken("a segment's length is not a header plus whole records", s.source, s.bytes, segment_records_);
        }
        const int src = s.source;
        const int count = (role == QUERIES_IN) ? core.recv_counts[src] : core.sent_counts[src];
        const int n_seg = (count > 0) ? (count + segment_records_ - 1) / segment_records_ : 0;
        const int cursor = next_from[src];
        if(cursor >= n_seg) {mode_d_stream_broken("a sender sent more segments than it counted", src, cursor, n_seg);}
        ModeDSegmentHeader h; memcpy(&h, base_[role] + (size_t) k * slot_bytes_, sizeof(h));
        const int got = (int) (body / (long long) record_bytes_[role]);
        const int want = records_in_segment(count, cursor);
        const int legal_status = (role == QUERIES_IN) ? (h.status == 0) : (h.status == 0 || h.status == 1);
        const int consistent = (h.source == src && h.round == round_ && h.records == got && legal_status);
        if(consistent && h.index > cursor && h.index < n_seg) {continue;}   /* ahead of its predecessor: held */
        out.slot = k; out.source = src; out.index = cursor; out.records = want;
        out.status = (consistent && h.index == cursor && got == want) ? h.status : 1;
        if(out.status) {errors_++;}
        next_from[src]++; taken_[role]++;
        s.source = -1;   /* handed over; the slot stays the caller's until release() */
        return true;
    }
    return false;
}

void ModeDSegmentStream::release(int role, int slot)
{
    Slot &s = slots_[role][slot];
    s.state = 0; s.source = -1; s.bytes = 0;
}

bool ModeDSegmentStream::round_complete() const
{
    if(posted_[QUERIES_OUT] != expected_[QUERIES_OUT] || posted_[REPLIES_OUT] != expected_[REPLIES_OUT]) {return false;}
    if(taken_[QUERIES_IN] != expected_[QUERIES_IN] || taken_[REPLIES_IN] != expected_[REPLIES_IN]) {return false;}
    for(int r = 0; r < ROLES; r++) {for(int k = 0; k < SLOTS; k++) {if(slots_[r][k].state != 0) {return false;}}}
    return true;
}
