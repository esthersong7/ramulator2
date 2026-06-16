import argparse
import math
import copy

model = "gpt-3-175B"

dhead = 128
max_L = 2048
data_size = 16 # FP 16

n_attacc = 8
max_n_hbm = 8
n_hbm = 5
n_channel = 16
n_pch = 2
n_rank = 2
n_bank = 4
n_bg = 4
n_row = pow(2, 14)
n_col = pow(2, 5)
prefetch_size = 32 # byte
n_mac = 16


# Granularity size
HBM_GS = {}
HBM_GS['col']     = prefetch_size
HBM_GS['row']     = n_col * HBM_GS['col']
HBM_GS['ba']      = n_row * HBM_GS['row'] 
HBM_GS['bg']      = n_bank * HBM_GS['ba'] 
HBM_GS['rank']     = n_bg * HBM_GS['bg'] 
HBM_GS['pch']     = n_rank * HBM_GS['rank'] 
HBM_GS['ch']      = n_pch * HBM_GS['pch']
HBM_GS['hbm']     = n_channel * HBM_GS['ch']
HBM_GS['attacc']  = max_n_hbm * HBM_GS['hbm']


## --------------------------------------  HBM memory space -----------------------------------------##
## ------|  legacy CH  |  pCH  |  rank  | BG | BA |  row index  |  column index  |  access granularity  |------ ##
## bits  |     4       |   1   |   1   | 2  | 2  |     14      |        5       |          5           |       ##

## ----------------------------  Commands -------------------------------##
## MACAB: 8tCK (tCCDLx 2)
##  WRGB: 4tCK (write to SRAM not DRAM)
##  MVSB: 4tCK
##  MVGB: 4tCK
##  SFM: 16tCK (for L = 256)

cmd_score_wrgb   = []
cmd_score_mac    = []
cmd_score_mvsb   = []
cmd_sfm          = []
cmd_context_mvgb  = []
cmd_context_mac  = []
cmd_context_mvsb = []

valid_channels = []

def cmd_list_reset():
  global cmd_score_wrgb, cmd_score_mac, cmd_score_mvsb, cmd_sfm
  global cmd_context_mvgb, cmd_context_mac, cmd_context_mvsb, valid_channels
  cmd_score_wrgb = []
  cmd_score_mac = []
  cmd_score_mvsb = []
  cmd_sfm = []
  cmd_context_mvgb = []
  cmd_context_mac = []
  cmd_context_mvsb = []
  valid_channels = []


def _spread_stride(total_items, steps):
  if total_items <= 0:
    return 0
  if steps <= 0:
    return total_items
  return max(1, math.ceil(total_items / steps))


def Attention(L,
              key_addr,
              val_addr,
              itr,
              valid_channel=n_channel,
              is_kv_load=True,
              channel_lens=None):
  valid_channel = int(math.ceil(valid_channel))
  if channel_lens is None:
    channel_lens = [int(L)] * valid_channel
  else:
    normalized = []
    for idx in range(valid_channel):
      if idx < len(channel_lens):
        normalized.append(max(0, int(channel_lens[idx])))
      else:
        normalized.append(max(0, int(L)))
    channel_lens = normalized

  cmd_score_wrgb.append([])
  cmd_score_mac.append([])
  cmd_score_mvsb.append([])
  cmd_sfm.append([])
  cmd_context_mvgb.append([])
  cmd_context_mac.append([])
  cmd_context_mvsb.append([])

  active_channels = [idx for idx, llen in enumerate(channel_lens) if llen > 0]
  valid_channels.append(len(active_channels))

  score_div = n_pch * n_rank * n_bg
  context_cp_div = n_pch * n_rank * n_bg * n_mac
  context_mac_div = n_pch * n_rank * n_bg

  score_steps = [
      math.ceil(llen / score_div) if llen > 0 else 0 for llen in channel_lens
  ]
  score_steps_max = max(score_steps) if score_steps else 0

  context_cols = [
      math.ceil(llen / context_cp_div) if llen > 0 else 0 for llen in channel_lens
  ]
  context_k_steps = [
      math.ceil(llen / context_mac_div) if llen > 0 else 0 for llen in channel_lens
  ]
  context_k_steps_max = max(context_k_steps) if context_k_steps else 0

  def score_cpvec(addr_offset, L):
    ## (pCH) C, C, R (MAC)
    ## write input vector to gemv buffer
    # number of partition = (R parallel units)

    # Broadcasting for pch, rank, bg
    for col_idx in range(math.ceil(dhead / n_mac)):
      for lch in active_channels:
        # GEMV buffer address, col granularity = 1
        addr = addr_offset + lch * HBM_GS['ch'] + col_idx
        hex_addr = hex(addr)[2:]
        cmd_score_wrgb[itr].append("PIM_WR_GB 0x{0:0>8}".format(hex_addr))

  def score_mac(addr_offset, L):
    ## (pCH) C, C, R (MAC)
    # MAC and move output vector to softmax buffer
    ## Vector (1 x k) x Matrix (k x n) multiplication
    ## GEMV unit = adder tree mode
    for n_idx in range(score_steps_max):
      cmd_score_mac[itr].append([])
      for k_idx in range(math.ceil(dhead / n_mac)): # 2
        idx = k_idx + n_idx * math.ceil(dhead / n_mac) 
        col_idx = idx % (int(HBM_GS['row'] / HBM_GS['col']))
        num_cols = int(idx / (int(HBM_GS['row'] / HBM_GS['col'])))
        bank_idx = num_cols % n_bank
        row_idx  = int(num_cols / n_bank)

        # Same bank command (rank)
        for lch in active_channels:
          if n_idx >= score_steps[lch]:
            continue
          addr = addr_offset + lch * HBM_GS['ch'] + bank_idx * HBM_GS['ba'] + \
                 row_idx * HBM_GS['row'] + col_idx * HBM_GS['col']
          hex_addr = hex(addr)[2:]
          cmd_score_mac[itr][-1].append("PIM_MAC_SB 0x{0:0>8}".format(hex_addr))
         ## parallelization

      ## MVSB command (Move to Softmax buffer) 
      ## A output element is generated for every n_idx
      need_mvsb = False
      for lch in active_channels:
        if n_idx < score_steps[lch] and (
            n_idx % 16 == 15 or n_idx == score_steps[lch] - 1):
          need_mvsb = True
          break
      if need_mvsb:
        cmd_score_mvsb[itr].append([])
        for bg_idx in range(n_bg):   
          for rank in range(n_rank):
            for lch in active_channels:
              if not (n_idx < score_steps[lch] and (
                  n_idx % 16 == 15 or n_idx == score_steps[lch] - 1)):
                continue
              addr = addr_offset + lch * HBM_GS['ch'] + rank * HBM_GS['rank'] + \
                          bg_idx * HBM_GS['bg']
              hex_addr = hex(addr)[2:]
              cmd_score_mvsb[itr][-1].append("PIM_MV_SB 0x{0:0>8}".format(hex_addr))

  def context_cpvec(addr_offset, L):
    ## (pCH) R, R, C (MAC)
    ## write input vector to gemv buffer
    ## number of partition = (BG and BA banks)

    # Data broadcasting for bg and ba
    for rank in range(n_rank):
      for bg_idx in range(n_bg):
        for lch in active_channels:
          for col_idx in range(context_cols[lch]):
            # GEMV buffer address, col granularity = 1
            addr = addr_offset + lch * HBM_GS['ch'] + rank * HBM_GS['rank'] + \
                   bg_idx * HBM_GS['bg'] + col_idx
            hex_addr = hex(addr)[2:]
            cmd_context_mvgb[itr].append("PIM_MV_GB 0x{0:0>8}".format(hex_addr))

  def context_mac(addr_offset, L):
    ## (pCH) R, R, C (MAC)
    # MAC and move output vector to softmax buffer
    ## Vector (1xk) x Matrix (k x n ) multiplication
    ## GEMV unit = mac mode
    for n_idx in range(math.ceil(dhead / (n_mac))):
      cmd_context_mac[itr].append([])
      for k_idx in range(context_k_steps_max):
        idx = k_idx + n_idx * context_k_steps_max
        col_idx = idx % (int(HBM_GS['row'] / HBM_GS['col']))
        num_cols = int(idx / (int(HBM_GS['row'] / HBM_GS['col'])))
        bank_idx = num_cols % n_bank
        row_idx  = int(num_cols / n_bank)

        for lch in active_channels:
          if k_idx >= context_k_steps[lch]:
            continue
          addr = addr_offset + lch * HBM_GS['ch'] + bank_idx * HBM_GS['ba'] + \
                 row_idx * HBM_GS['row'] + col_idx * HBM_GS['col']
          hex_addr = hex(addr)[2:]
          cmd_context_mac[itr][-1].append("PIM_MAC_SB 0x{0:0>8}".format(hex_addr))

      ## parallelization. Generate 16 elements per n_idx
      cmd_context_mvsb[itr].append([])
      for rank in range(n_rank):
        for lch in active_channels:
          addr = addr_offset + lch * HBM_GS['ch'] + rank * HBM_GS['rank']
          hex_addr = hex(addr)[2:]
          cmd_context_mvsb[itr][-1].append("PIM_MV_SB 0x{0:0>8}".format(hex_addr))

  def softmax(L):
    for lch in active_channels:
      addr = lch * HBM_GS['ch'] 
      hex_addr = hex(addr)[2:]
      cmd_sfm[itr].append("PIM_SFM 0x{0:0>8}".format(hex_addr))

  # Load Key cache only on first GQA iteration
  if is_kv_load:
    score_cpvec(key_addr, L)

  score_mac(key_addr, L)

  softmax(L)

  # Load Value cache only on first GQA iteration
  if is_kv_load:
    context_cpvec(val_addr, L)

  context_mac(val_addr, L)


def run_attention(dhead, num_kv_heads, gqa_group_size, L, window_size, trace_file_name):
  partition_tokens = L if L <= window_size else window_size
  partition_size = max(
      1, math.ceil(partition_tokens * dhead / (n_pch * n_rank * n_bg * n_bank)))
  v_offset = pow(2, 23) 
  

  cmd_list_reset()

  if L <= window_size:
    num_kv_heads_per_channel = math.ceil(num_kv_heads / n_channel) if num_kv_heads > 0 else 0
    num_itr = num_kv_heads_per_channel * gqa_group_size

    for itr in range(num_itr):
      kv_round = itr // gqa_group_size
      gqa_idx = itr % gqa_group_size

      remaining = max(0, num_kv_heads - kv_round * n_channel)
      valid_channel = min(n_channel, remaining)
      if valid_channel <= 0:
        continue

      key_addr = kv_round * partition_size
      val_addr = key_addr + v_offset
      channel_lens = [L] * valid_channel
      Attention(L,
                key_addr,
                val_addr,
                itr,
                valid_channel=valid_channel,
                is_kv_load=(gqa_idx == 0),
                channel_lens=channel_lens)
  else:
    windows_per_shard = L / window_size
    num_kv_windows_per_hbm = math.ceil(num_kv_heads * windows_per_shard)
    if num_kv_windows_per_hbm > n_channel:
      raise ValueError(
          f"num_kv_windows_per_hbm({num_kv_windows_per_hbm}) exceeds n_channel({n_channel}) "
          f"for L={L}, num_kv_heads={num_kv_heads}, window_size={window_size}")

    num_kvwindows_per_ch = math.ceil(num_kv_windows_per_hbm / n_channel) if num_kv_windows_per_hbm > 0 else 0
    num_itr = num_kvwindows_per_ch * gqa_group_size

    if num_kvwindows_per_ch > 1:
      raise ValueError(
          f"Expected num_kvwindows_per_ch == 1 for long-context path, got {num_kvwindows_per_ch}")

    full_windows_per_head = L // window_size
    tail_len = L % window_size
    num_full_windows = min(num_kv_windows_per_hbm, num_kv_heads * full_windows_per_head)
    num_tail_windows = num_kv_windows_per_hbm - num_full_windows

    channel_lens = [window_size] * num_full_windows
    if tail_len > 0:
      channel_lens += [tail_len] * num_tail_windows
    else:
      channel_lens += [window_size] * num_tail_windows

    valid_channel = len(channel_lens)
    print(f"Window-aware mode: L={L}, window_size={window_size}")
    print(f"  windows_per_shard={windows_per_shard:.4f}")
    print(f"  num_kv_heads={num_kv_heads}, num_kv_windows_per_hbm={num_kv_windows_per_hbm}")
    print(f"  full_windows={num_full_windows}, tail_windows={num_tail_windows}, tail_len={tail_len}")
    print(f"  gqa_group_size={gqa_group_size}, num_itr={num_itr}")

    for itr in range(num_itr):
      kv_round = itr // gqa_group_size
      gqa_idx = itr % gqa_group_size

      key_addr = kv_round * partition_size
      val_addr = key_addr + v_offset
      Attention(window_size,
                key_addr,
                val_addr,
                itr,
                valid_channel=valid_channel,
                is_kv_load=(gqa_idx == 0),
                channel_lens=channel_lens)


  ##-- Ovelapping Commands --##
  barrier = []
  for lch in range(n_channel):
    addr = lch * HBM_GS['ch']
    hex_addr = hex(addr)[2:]
    barrier.append("PIM_BARRIER 0x{0:0>8}".format(hex_addr))

  def score_group_len(idx):
    return len(cmd_score_mvsb[idx]) if len(cmd_score_mvsb[idx]) > 0 else 0

  total_cmd = []
  for i in range(0, num_itr -1, 2):

    # Head0: Score
      ## WRGB
    total_cmd += cmd_score_wrgb[i]
      ## dummy MAC
    if i == 0 and len(cmd_score_mac[i]) > 0:
      dummy_cnt = min(valid_channels[i], len(cmd_score_mac[i][0]))
      for j in range(dummy_cnt):
        total_cmd.append(cmd_score_mac[i][0][j])
      ## BARRIER
    total_cmd += barrier

    length = max(score_group_len(i), score_group_len(i + 1))
    for j in range(0, length+1):
      ## MAC (Head0)
      if not j == length:
        stride = 16;
        for k in range(stride):
          if (j*stride+k) >= len(cmd_score_mac[i]):
            break;
          total_cmd += cmd_score_mac[i][j*stride+k]
      ## MVSB (Head0)
      if not j == 0:
        if (j - 1) < len(cmd_score_mvsb[i]):
          total_cmd += cmd_score_mvsb[i][j-1]
      ## WRGB (Head1)
      if not j == length:
        stride = _spread_stride(len(cmd_score_wrgb[i + 1]), length)
        for k in range(stride):
          if (j*stride+k) >= len(cmd_score_wrgb[i+1]):
            break;
          total_cmd.append(cmd_score_wrgb[i+1][j*stride + k])
      ## BARRIER
      if not j == length:
        total_cmd += barrier

    # Head0: SoftMax, Head1: Score
    for j in range(0, length+1):
      ## MAC (Head1)
      if not j == length:
        stride = 16;
        for k in range(stride):
          if (j*stride+k) >= len(cmd_score_mac[i+1]):
            break;
          total_cmd += cmd_score_mac[i+1][j*stride+k]
      ## MVSB (Head1)
      if not j == 0:
        if (j - 1) < len(cmd_score_mvsb[i + 1]):
          total_cmd += cmd_score_mvsb[i+1][j-1]
      ## SFM (Head0)
      if j == 0:
        total_cmd += cmd_sfm[i]
      ## MVGB (Head0)
      mvgb_steps = max(1, math.ceil(length / 2)) if length > 0 else 0
      if not j == length and mvgb_steps > 0:
        start_j = length - mvgb_steps
        if j >= start_j:
          phase_j = j - start_j
          stride = _spread_stride(len(cmd_context_mvgb[i]), mvgb_steps)
          for k in range(stride):
            mvgb_idx = phase_j * stride + k
            if mvgb_idx >= len(cmd_context_mvgb[i]):
              break
            total_cmd.append(cmd_context_mvgb[i][mvgb_idx])
      ## BARRIER
      if not j == length:
        total_cmd += barrier

    # Head0: Context, Head1: Softmax
    length = max(len(cmd_context_mac[i]), len(cmd_context_mac[i + 1]))
    for j in range(0, length+1):
      ## MAC (Head0)
      if not j == length:
        if j < len(cmd_context_mac[i]):
          total_cmd += cmd_context_mac[i][j]
      ## MVSB (Head0)
      if not j == 0:
        if (j - 1) < len(cmd_context_mvsb[i]):
          total_cmd += cmd_context_mvsb[i][j-1]
      ## SFM (Head1)
      if j == 0:
        total_cmd += cmd_sfm[i+1]
      ## MVGB (Head1)
      mvgb_steps = max(1, math.ceil(length / 2)) if length > 0 else 0
      if not j == length and mvgb_steps > 0:
        start_j = length - mvgb_steps
        if j >= start_j:
          phase_j = j - start_j
          stride = _spread_stride(len(cmd_context_mvgb[i + 1]), mvgb_steps)
          for k in range(stride):
            mvgb_idx = phase_j * stride + k
            if mvgb_idx >= len(cmd_context_mvgb[i + 1]):
              break
            total_cmd.append(cmd_context_mvgb[i + 1][mvgb_idx])
      ## BARRIER
      if not j == length:
        total_cmd += barrier

    # Head1: Context
    length = len(cmd_context_mac[i + 1])
    for j in range(0, length+1):
      ## MAC (Head0)
      if not j == length:
        if j < len(cmd_context_mac[i + 1]):
          total_cmd += cmd_context_mac[i + 1][j]
      ## MVSB (Head0)
      if not j == 0:
        if (j - 1) < len(cmd_context_mvsb[i + 1]):
          total_cmd += cmd_context_mvsb[i + 1][j-1]
      ## BARRIER
      if not j == length:
        total_cmd += barrier


  if num_itr % 2 != 0:
    i = num_itr - 1

    # Score
      ## WRGB
    total_cmd += cmd_score_wrgb[i]
      ## BARRIER
    total_cmd += barrier

    length = score_group_len(i)
    for j in range(0, length+1):
      ## MAC
      if not j == length:
        stride = 16;
        for k in range(stride):
          if (j*stride+k) >= len(cmd_score_mac[i]):
            break;
          total_cmd += cmd_score_mac[i][j*stride+k]
      ## MVSB
      if not j == 0:
        if (j - 1) < len(cmd_score_mvsb[i]):
          total_cmd += cmd_score_mvsb[i][j-1]
      ## BARRIER
      if not j == length:
        total_cmd += barrier

    # SoftMax
    ## SFM (Head0)
    total_cmd += cmd_sfm[i]
    ## MVGB (Head0)
    total_cmd += cmd_context_mvgb[i]
    ## BARRIER
    total_cmd += barrier

    # Context
    length = len(cmd_context_mac[i])
    for j in range(0, length+1):
      ## MAC
      if not j == length:
        if j < len(cmd_context_mac[i]):
          total_cmd += cmd_context_mac[i][j]
      ## MVSB
      if not j == 0:
        if (j - 1) < len(cmd_context_mvsb[i]):
          total_cmd += cmd_context_mvsb[i][j-1]
      ## BARRIER
      if not j == length:
        total_cmd += barrier


  trace_file = open(trace_file_name, 'w')
  for cmd in total_cmd:
    trace_file.write(cmd + "\n")

  trace_file.close()

def main():
  global dhead, max_batch_size, max_L, data_size, n_mac


  parser = argparse.ArgumentParser(description="Output path and operation infos",
                               formatter_class=argparse.ArgumentDefaultsHelpFormatter)
 
  parser.add_argument("-dh", "--dhead", type=int, default=128, 
                      help="dhead, default= 128")
  parser.add_argument("-nh", "--nhead", type=int, default=64,
                      help="Number of Q heads per HBM, default=64")
  parser.add_argument("--num_kv_heads", type=int, required=True,
                      help="Number of KV heads per HBM (for GQA)")
  parser.add_argument("--gqa_group_size", type=int, default=1,
                      help="GQA group size (1=MHA), default=1")
  parser.add_argument("-l", "--seqlen", type=int, default=2048,
                      help="Sequence length L, default= 2048")
  parser.add_argument("--window_size", type=int, default=65536,
                      help="Window size (tokens per channel), default=64K")
  parser.add_argument("-maxl", "--maxlen", type=int, default=4096, 
                      help="maximum L, default= 4096")
  parser.add_argument("-db", "--dbyte", type=int, default=2, 
                      help="data type (B), default= 2")
  parser.add_argument("-o", "--output", type=str, default="attacc_bg.trace", 
                      help="output path")

  args = parser.parse_args()

  dhead = args.dhead
  max_L = args.maxlen
  L = args.seqlen
  n_head_per_hbm = args.nhead
  num_kv_heads = args.num_kv_heads
  gqa_group_size = args.gqa_group_size
  window_size = args.window_size

  data_size = args.dbyte
  n_mac = int(HBM_GS['col'] / data_size)

  print("------   Make a trace of bankgroup-level AttAcc   ------")

  args_dict = vars(args)
  print("All Arguments:")
  for key, value in args_dict.items():
      print(f"     {key}: {value}")
  print("---------------------------------------------------")
  run_attention(dhead, num_kv_heads, gqa_group_size, L, window_size, args.output)


if __name__ == "__main__":
  main()
