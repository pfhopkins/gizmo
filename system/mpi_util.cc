/** \file
    MPI utility functions.
*/
/*!
 * This file was originally part of the GADGET3 code developed by
 * Volker Springel. The code has been modified
 * in part (cleaned up, some routines re-organized and consolidated and a 
 * couple others added, and updated in various places to properly interact with newer
 * libraries and compilers) by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */

#include <mpi.h>
#include <string.h>
#include <limits.h>
#include <vector>
#include "../declarations/allvars.h"
#include "../core/proto.h"


/** Calculates the recv_count, send_offset, and recv_offset arrays based on the send_count. Returns nimportbytes, the total number of
    bytes to be received. If an identical set of copies are to be sent to all tasks, set send_identical=1 and the send_offset will be zero for all tasks.
    All arrays should be allocated with NTask size. */
int mpi_calculate_offsets(int *send_count, int *send_offset, int *recv_count, int *recv_offset, int send_identical)
{
  // Exchange the send/receive counts
  MPI_Alltoall(send_count, 1, MPI_INT, recv_count, 1, MPI_INT, MPI_COMM_WORLD);
  
  int nimportbytes = 0;
  recv_offset[0] = 0;
  send_offset[0] = 0;
  int j;
  for(j = 0; j < NTask; j++)
    {
      nimportbytes += recv_count[j];

      if(j > 0)
	    {
	      send_offset[j] = send_offset[j - 1] + (send_identical ? 0 : send_count[j - 1]);
	      recv_offset[j] = recv_offset[j - 1] + recv_count[j - 1];
	    }
    }
  return nimportbytes;
}


/** Compare function used to sort an array of int pointers into order of the pointer targets. */
int intpointer_compare(const void *a, const void *b)
{
  if((**(int **) a) < (**(int **) b)) {return -1;}
  if((**(int **) a) > (**(int **) b)) {return +1;}
  return 0;
}


/* Persistent node-local (shared-memory) communicator and the counts derived from
   it. MPI_COMM_WORLD is split once by shared-memory node and the result is kept for
   the run, so anything that needs node-scoped grouping (node count, node-shared
   memory windows) uses the same single communicator rather than re-splitting. */
MPI_Comm GizmoNodeComm       = MPI_COMM_NULL;
int      GizmoNodeRankOfTask = 0;   /* this task's rank within its node */
int      GizmoRanksThisNode  = 1;   /* MPI tasks sharing this node */
int      GizmoNodeCount      = 1;   /* number of distinct shared-memory nodes */

/** Build the persistent node-local communicator and its derived counts. The first
    (initializing) call is COLLECTIVE over MPI_COMM_WORLD -- it does an Allreduce to
    count nodes -- so it must run on all ranks; it is invoked once at startup. Later
    calls are local no-ops. Not for arbitrary subset-of-ranks use. */
void gizmo_node_comm_init(void)
{
    if(GizmoNodeComm != MPI_COMM_NULL) {return;}
    int mpi_init = 0;
    MPI_Initialized(&mpi_init);
    if(!mpi_init) {return;}
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &GizmoNodeComm);
    MPI_Comm_rank(GizmoNodeComm, &GizmoNodeRankOfTask);
    MPI_Comm_size(GizmoNodeComm, &GizmoRanksThisNode);
    int is_node_lead = (GizmoNodeRankOfTask == 0) ? 1 : 0;
    MPI_Allreduce(&is_node_lead, &GizmoNodeCount, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
}

/** Free the persistent node-local communicator if active and MPI has not finalized. */
void gizmo_node_comm_finalize(void)
{
    if(GizmoNodeComm == MPI_COMM_NULL) {return;}
    int mpi_fin = 0;
    MPI_Finalized(&mpi_fin);
    if(!mpi_fin) {MPI_Comm_free(&GizmoNodeComm);}
    GizmoNodeComm = MPI_COMM_NULL;
    GizmoNodeRankOfTask = 0;
    GizmoRanksThisNode = 1;
    GizmoNodeCount = 1;
}

/** Function to calculate the number of unique -nodes- (shared memory machine structures), not MPI tasks, on which we are running.
    often this is specified by global variables by the runtime commands or job scheduler but that is machine-dependent, so we want a
    way to check internally for some memory allocation purposes. */
int getNodeCount(void)
{
    gizmo_node_comm_init();
    return GizmoNodeCount;
}



/** Sort an opaque array into increasing order of an int field, given by the specified offset. (This would typically be field indicating
    the task.) Returns a sorted copy of the data array, that needs to be myfreed.

    We do this by sorting an array of pointers to the task field, and then using this array to deduce the reordering of the data
    array. Unfortunately this means making a copy of the data, but this just replaces the copy after the mpi_exchange_buffers anyway.  */
void sort_based_on_field(void *data, int field_offset, int n_items, int item_size, void **data2ptr)
{
  int i;
  int **perm;
  *data2ptr = (char *)mymalloc_movable(data2ptr, "data2", n_items * item_size);
  perm = (int **)mymalloc("perm", n_items * sizeof(*perm));

  for(i = 0; i < n_items; ++i)
    perm[i] = (int *) ((char *) data + i * item_size + field_offset);

  qsort(perm, n_items, sizeof(*perm), intpointer_compare);
  // reorder data into data2
  for(i = 0; i < n_items; ++i)
    {
      size_t orig_pos = ((char *) perm[i] - ((char *) data + field_offset)) / item_size;
      if (!(((char *) perm[i] - ((char *) data + field_offset)) % item_size == 0)) terminate("something wrong here!");
      memcpy((char*)*data2ptr + item_size * i, (char *) data + item_size * orig_pos, item_size);
    }

  myfree(perm);
}


/** This function distributes the members in an opaque structure to the tasks based on a task field given by a specified offset into
    the opaque struct. The task field must have int type. n_items is updated to the new size of data. max_n is the allocated size of
    the data array, and is updated if a realloc is necessary.  */
void mpi_distribute_items_to_tasks(void *data, int task_offset, int *n_items, int *max_n, int item_size)
{
  int i;

  for(i = 0; i < NTask; i++) Send_count[i] = 0;

  for(i = 0; i < *n_items; i++)   /* find Send_count for each task */
    {
      int task = *((int *) ((char *) data + i * item_size + task_offset));
      if (!(task >= 0 && task < NTask)) terminate("wrong task number!");
      Send_count[task] += item_size;
    }

  void *data2;
  sort_based_on_field(data, task_offset, *n_items, item_size, &data2);   /* sort data based on target task */

  int nimportbytes = mpi_calculate_offsets(Send_count, Send_offset, Recv_count, Recv_offset, 0);   /* calculate offsets of send and receive buffers */
  if (nimportbytes % item_size !=0) terminate("should not happen!");
  int nimport = nimportbytes/item_size;
  
  if(*max_n < nimport)   /* realloc data if too small */
    {
      data = (char *)myrealloc_movable(data, nimportbytes);
      *max_n = nimport;
    }

  MPI_Alltoallv(data2, Send_count, Send_offset, MPI_BYTE, data, Recv_count, Recv_offset, MPI_BYTE, MPI_COMM_WORLD);   /* exchange data */
  
  myfree(data2);

  *n_items = nimport;
}



int MPI_Sizelimited_Sendrecv(void *sendbuf0, size_t sendcount, MPI_Datatype sendtype,
                             int dest, int sendtag, void *recvbuf0, size_t recvcount,
                             MPI_Datatype recvtype, int source, int recvtag, MPI_Comm comm,
                             MPI_Status *status)
{
    int iter = 0, size_sendtype, size_recvtype, send_now, recv_now;
    char *sendbuf = (char *)sendbuf0;
    char *recvbuf = (char *)recvbuf0;

    if(dest != source) endrun(3);
    
    MPI_Type_size(sendtype, &size_sendtype);
    MPI_Type_size(recvtype, &size_recvtype);
    
    if(dest == ThisTask)
    {
        memcpy(recvbuf, sendbuf, recvcount * size_recvtype);
        return 0;
    }
    
    size_t count_limit = comm_buffer_bytes() / size_sendtype;
    size_t count_limit_intmax = INT_MAX;
    if(count_limit_intmax < count_limit) {count_limit = count_limit_intmax;}
    
    while(sendcount > 0 || recvcount > 0)
    {
        if(sendcount > count_limit)
        {
            send_now = count_limit;
            iter++;
        }
        else
            send_now = sendcount;
        
        if(recvcount > count_limit)
            recv_now = count_limit;
        else
            recv_now = recvcount;
        
        MPI_Sendrecv(sendbuf, send_now, sendtype, dest, sendtag,
                     recvbuf, recv_now, recvtype, source, recvtag, comm, status);
        
        sendcount -= send_now;
        recvcount -= recv_now;
        
        sendbuf += send_now * size_sendtype;
        recvbuf += recv_now * size_recvtype;
    }
    return 0;
}



/* element 0, 1: sum; element 2: min */
static void mpi_sparse_counts_op(void *in, void *inout, int *len, MPI_Datatype *dt)
{
    long long *a = (long long *) in, *b = (long long *) inout;
    for(int k = 0; k + 3 < *len; k += 4) {b[k] += a[k]; b[k+1] += a[k+1]; if(a[k+2] < b[k+2]) {b[k+2] = a[k+2];} b[k+3] += a[k+3];}
}

/*! The neighbour loops' per-pass handshake without an Alltoall. Each rank learns recv_count[r] = what rank r
 *  sends it (send_count[] on r), and flags_out = {sum, sum, min, sum} over ranks of flags_in. The counts travel only
 *  between ranks that exchange something: synchronous sends to the nonzero destinations, then a nonblocking
 *  barrier entered once they are matched, receiving whatever arrives until the barrier completes (the NBX
 *  pattern; Hoefler, Siebert & Lumsdaine 2010). The reduction runs alongside. Results are identical to an
 *  Alltoall of the counts plus an Allreduce of the flags; the cost is one barrier rather than an all-pairs exchange
 *  when few ranks export. Consecutive calls alternate tags: a rank can only start call k+1 after every rank has
 *  entered call k's barrier, so a message of call k+1 is never taken for one of call k.
 *  The reduction and barrier run on a private duplicate of MPI_COMM_WORLD: OpenMPI's libnbc tags each nonblocking
 *  collective with the next of a decreasing sequence, and pml/ucx keeps only 24 tag bits, so on a shared communicator
 *  call 2^23-67 puts the barrier on tag 106, its messages are taken by the probe below and the handshake hangs. On
 *  their own communicator the collectives can only alias each other, 2^24 operations apart. The counts must stay on
 *  MPI_COMM_WORLD for the same reason. */
void mpi_sparse_counts(const int *send_count, int *recv_count, const long long flags_in[4], long long flags_out[4])
{
    static MPI_Op op = MPI_OP_NULL; static int parity = 0; static MPI_Comm coll_comm = MPI_COMM_NULL;
    if(op == MPI_OP_NULL) {MPI_Op_create(mpi_sparse_counts_op, 1, &op);}
    if(coll_comm == MPI_COMM_NULL) {MPI_Comm_dup(MPI_COMM_WORLD, &coll_comm);} /* collective: every rank makes its first call here at the same point */
    int tag = parity ? TAG_SPARSE_COUNTS_B : TAG_SPARSE_COUNTS_A; parity ^= 1;
    MPI_Request red; long long fin[4] = {flags_in[0], flags_in[1], flags_in[2], flags_in[3]};
    MPI_Iallreduce(fin, flags_out, 4, MPI_LONG_LONG, op, coll_comm, &red);
    for(int r = 0; r < NTask; r++) {recv_count[r] = 0;}
    recv_count[ThisTask] = send_count[ThisTask];
    std::vector<MPI_Request> sreq;
    for(int r = 0; r < NTask; r++) {if(r != ThisTask && send_count[r] > 0) {sreq.emplace_back(); MPI_Issend(&send_count[r], 1, MPI_INT, r, tag, MPI_COMM_WORLD, &sreq.back());}}
    MPI_Request bar = MPI_REQUEST_NULL; int in_barrier = 0;
    while(1)
    {
        int flag; MPI_Status st;
        MPI_Iprobe(MPI_ANY_SOURCE, tag, MPI_COMM_WORLD, &flag, &st);
        if(flag) {MPI_Recv(&recv_count[st.MPI_SOURCE], 1, MPI_INT, st.MPI_SOURCE, tag, MPI_COMM_WORLD, MPI_STATUS_IGNORE); continue;}
        if(!in_barrier)
        {
            int sent = 1; if(!sreq.empty()) {MPI_Testall((int) sreq.size(), sreq.data(), &sent, MPI_STATUSES_IGNORE);}
            if(sent) {MPI_Ibarrier(coll_comm, &bar); in_barrier = 1;}
        }
        else {int done; MPI_Test(&bar, &done, MPI_STATUS_IGNORE); if(done) {break;}}
    }
    MPI_Wait(&red, MPI_STATUS_IGNORE);
}


/*! Point-to-point exchange with every partner at once, in place of a loop of blocking MPI_Sendrecv over
 *  ngrp in [ngrp_lo, ngrp_hi) with partner ThisTask^ngrp. To rank r it sends scount[r] items of ssize bytes
 *  starting at item soff[r] of sbuf, and receives rcount[r] items of rsize bytes at item roff[r] of rbuf.
 *  A NULL soff/roff means the items are packed in partner order, as the blocking loop's running offset
 *  placed them, so buffers are laid out exactly as before. Messages above INT_MAX bytes go in pieces, which
 *  MPI's per-pair ordering keeps in sequence. */
void mpi_exchange_with_partners(int ngrp_lo, int ngrp_hi, int tag,
                                char *sbuf, const int *scount, const int *soff, size_t ssize,
                                char *rbuf, const int *rcount, const int *roff, size_t rsize)
{
    std::vector<MPI_Request> req; req.reserve(4 * NTask);
    size_t s_seq = 0, r_seq = 0;
    for(int ngrp = ngrp_lo; ngrp < ngrp_hi; ngrp++)
    {
        int r = ThisTask ^ ngrp;
        if(r >= NTask) {continue;}
        size_t s_at = soff ? (size_t) soff[r] : s_seq, r_at = roff ? (size_t) roff[r] : r_seq;
        s_seq += scount[r]; r_seq += rcount[r];
        for(size_t done = 0, n = (size_t) rcount[r] * rsize; done < n;)
        {
            int piece = (int) ((n - done < (size_t) INT_MAX) ? (n - done) : (size_t) INT_MAX);
            req.emplace_back(); MPI_Irecv(rbuf + r_at * rsize + done, piece, MPI_BYTE, r, tag, MPI_COMM_WORLD, &req.back()); done += piece;
        }
        for(size_t done = 0, n = (size_t) scount[r] * ssize; done < n;)
        {
            int piece = (int) ((n - done < (size_t) INT_MAX) ? (n - done) : (size_t) INT_MAX);
            req.emplace_back(); MPI_Isend(sbuf + s_at * ssize + done, piece, MPI_BYTE, r, tag, MPI_COMM_WORLD, &req.back()); done += piece;
        }
    }
    if(!req.empty()) {MPI_Waitall((int) req.size(), req.data(), MPI_STATUSES_IGNORE);}
}
