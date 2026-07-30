import argparse
import math
import copy
import json
import os
import random

try:
  import numpy as np
except Exception:
  np = None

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
HBM_GS['rank']    = n_bg * HBM_GS['bg'] 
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

cmd_estimate_wrgb = []
cmd_estimate_mac = []
cmd_estimate_mvsb = []
cmd_topk = []
cmd_score_wrgb = []
cmd_score_mac = []
cmd_score_mvsb = []
cmd_sfm = []
cmd_context_mvgb = []
cmd_context_mac = []
cmd_context_mvsb = []
cmd_norm_mvgb = []
cmd_norm_mac = []
cmd_norm_mvsb = []
cmd_cos_mvgb = []
cmd_cos_mac = []
cmd_cos_mvsb = []

valid_channels = []

def cmd_list_reset():
  global cmd_estimate_wrgb, cmd_estimate_mac, cmd_estimate_mvsb, cmd_topk
  global cmd_score_wrgb, cmd_score_mac, cmd_score_mvsb, cmd_sfm
  global cmd_context_mvgb, cmd_context_mac, cmd_context_mvsb, valid_channels
  global cmd_norm_mvgb, cmd_norm_mac, cmd_norm_mvsb
  global cmd_cos_mvgb, cmd_cos_mac, cmd_cos_mvsb
  cmd_estimate_wrgb = []
  cmd_estimate_mac = []
  cmd_estimate_mvsb = []
  cmd_topk = []
  cmd_score_wrgb = []
  cmd_score_mac = []
  cmd_score_mvsb = []
  cmd_sfm = []
  cmd_context_mvgb = []
  cmd_context_mac = []
  cmd_context_mvsb = []
  cmd_norm_mvgb = []
  cmd_norm_mac = []
  cmd_norm_mvsb = []
  cmd_cos_mvgb = []
  cmd_cos_mac = []
  cmd_cos_mvsb = []
  valid_channels = []


def _spread_stride(total_items, steps):
  if total_items <= 0:
    return 0
  if steps <= 0:
    return total_items
  return max(1, math.ceil(total_items / steps))


def _load_sparse_scores(bitmap_path):
  """Load token_scores [H, S] from NPZ."""
  if np is None:
    raise RuntimeError("numpy is required when --sparse_bitmap_path is provided")
  if not os.path.exists(bitmap_path):
    raise FileNotFoundError(f"sparse bitmap path not found: {bitmap_path}")
  data = np.load(bitmap_path)
  if 'token_scores' not in data:
    raise KeyError(
        f"sparse bitmap npz missing key 'token_scores': {bitmap_path}")
  scores = np.asarray(data['token_scores'], dtype=np.float32)
  if scores.ndim == 3 and scores.shape[0] == 1:
    scores = scores[0]
  if scores.ndim != 2:
    raise ValueError(
        f"token_scores must be 2D [H, S], got shape {scores.shape}")
  return scores


def _load_precomputed_bitmap(bitmap_path):
  """Load precomputed bitmap [H, S] bool from NPZ.

  Returns:
    (bitmap_2d, meta_dict) if key 'bitmap' exists
    (None, None) otherwise
  """
  if np is None:
    raise RuntimeError("numpy is required when --sparse_bitmap_path is provided")
  if not os.path.exists(bitmap_path):
    raise FileNotFoundError(f"sparse bitmap path not found: {bitmap_path}")
  data = np.load(bitmap_path)
  if 'bitmap' not in data:
    return None, None

  bitmap = np.asarray(data['bitmap'])
  if bitmap.ndim == 3 and bitmap.shape[0] == 1:
    bitmap = bitmap[0]
  if bitmap.ndim != 2:
    raise ValueError(
        f"bitmap must be 2D [H, S], got shape {bitmap.shape} in {bitmap_path}")

  meta = {}
  if 'chunk_tokens' in data:
    try:
      meta['chunk_tokens'] = int(np.asarray(data['chunk_tokens']).reshape(-1)[0])
    except Exception:
      pass
  if 'sparse_ratio' in data:
    try:
      meta['sparse_ratio'] = float(np.asarray(data['sparse_ratio']).reshape(-1)[0])
    except Exception:
      pass
  if 'source_npz' in data:
    try:
      meta['source_npz'] = str(np.asarray(data['source_npz']).reshape(-1)[0])
    except Exception:
      pass
  for key in ('bitmap_order', 'total_seq_len', 'decode_step'):
    if key in data:
      try:
        value = np.asarray(data[key]).reshape(-1)[0]
        if key in ('total_seq_len', 'decode_step'):
          meta[key] = int(value)
        else:
          meta[key] = str(value)
      except Exception:
        pass

  return bitmap.astype(bool), meta


def _load_sparse_thresholds(threshold_path,
                            expected_heads,
                            expected_seq_len,
                            expected_chunk_tokens=None,
                            expected_sparse_ratio=None,
                            expected_source_npz=None):
  if np is None:
    raise RuntimeError("numpy is required when --sparse_threshold_path is provided")
  if not threshold_path:
    raise ValueError("missing sparse threshold path")
  if not os.path.exists(threshold_path):
    raise FileNotFoundError(
        f"sparse threshold json not found: {threshold_path}")

  with open(threshold_path, 'r') as f:
    meta = json.load(f)

  if 'per_head_thresholds' not in meta:
    raise KeyError(
        f"threshold json missing key 'per_head_thresholds': {threshold_path}")
  thresholds = np.asarray(meta['per_head_thresholds'], dtype=np.float32)
  if thresholds.ndim != 1:
    raise ValueError(
        f"per_head_thresholds must be 1D in {threshold_path}, got shape {thresholds.shape}"
    )
  if thresholds.shape[0] != int(expected_heads):
    raise ValueError(
        f"threshold head mismatch: json={thresholds.shape[0]} vs token_scores={expected_heads}"
    )

  json_heads = int(meta.get('num_heads', -1))
  json_seq = int(meta.get('seq_len', -1))
  if json_heads != int(expected_heads):
    raise ValueError(
        f"threshold json num_heads mismatch: json={json_heads}, expected={expected_heads}"
    )
  if json_seq != int(expected_seq_len):
    raise ValueError(
        f"threshold json seq_len mismatch: json={json_seq}, expected={expected_seq_len}"
    )

  if expected_chunk_tokens is not None:
    json_chunk = int(meta.get('chunk_tokens', -1))
    if json_chunk != int(expected_chunk_tokens):
      raise ValueError(
          f"threshold json chunk_tokens mismatch: json={json_chunk}, expected={expected_chunk_tokens}"
      )

  if expected_sparse_ratio is not None:
    if 'sparse_ratio' not in meta:
      raise KeyError(
          f"threshold json missing key 'sparse_ratio': {threshold_path}")
    json_ratio = float(meta['sparse_ratio'])
    expected_ratio = float(expected_sparse_ratio)
    tol = 1e-6 * max(1.0, abs(json_ratio), abs(expected_ratio))
    if abs(json_ratio - expected_ratio) > tol:
      raise ValueError(
          f"threshold json sparse_ratio mismatch: json={json_ratio}, expected={expected_ratio}"
      )

  if expected_source_npz is not None:
    source_npz = meta.get('source_npz', None)
    if not source_npz:
      raise KeyError(f"threshold json missing key 'source_npz': {threshold_path}")
    if os.path.abspath(str(source_npz)) != os.path.abspath(str(expected_source_npz)):
      raise ValueError(
          "threshold json source_npz mismatch: "
          f"json={source_npz}, expected={expected_source_npz}")

  return thresholds, meta


def _bitmap_from_scores(scores_2d, per_head_thresholds, chunk_tokens):
  """scores > per-head threshold 후 chunk 단위로 pooling.
  반환: [H, S] bool (chunk 단위로 정렬됨)
  """
  H, S = scores_2d.shape
  thresholds = np.asarray(per_head_thresholds, dtype=np.float32)
  if thresholds.ndim != 1 or thresholds.shape[0] != H:
    raise ValueError(
        f"per_head_thresholds must be shape [H], got {thresholds.shape} for H={H}")
  total_chunks = math.ceil(S / chunk_tokens)
  padded = total_chunks * chunk_tokens
  if padded > S:
    buf = np.full((H, padded), -np.inf, dtype=np.float32)
    buf[:, :S] = scores_2d
  else:
    buf = scores_2d
  threshold_broadcast = thresholds.reshape(H, 1, 1)
  chunk_any = (buf.reshape(H, total_chunks, chunk_tokens) >
               threshold_broadcast).any(axis=-1)
  return np.repeat(chunk_any, chunk_tokens, axis=1)[:, :S]


def _build_bitmap_indices_for_channels(bitmap_2d,
                                       channel_windows,
                                       kv_head_offset=0,
                                       starc_mode=False,
                                       gqa_group_size=1):
  """bitmap [H, S]와 channel_windows로 channel별 선택 token index 리스트 반환.

  - non-STARC: 기존과 동일하게 단일 row 기반으로 [channel][token_idx] 반환
  - STARC: gqa_group_size개의 row를 묶어 [gqa][channel][token_idx] 반환
  """
  H = bitmap_2d.shape[0]

  def _row_to_channel_indices(row_1d):
    out = []
    for _, win_start, win_len in channel_windows:
      if win_len <= 0:
        out.append([])
        continue
      e = min(row_1d.shape[0], win_start + win_len)
      if win_start >= row_1d.shape[0]:
        out.append([])
        continue
      local = row_1d[win_start:e]
      out.append(np.where(local)[0].astype(np.int64).tolist())
    return out

  if not starc_mode:
    row = bitmap_2d[int(kv_head_offset) % H, :]
    return _row_to_channel_indices(row)

  gqa = max(1, int(gqa_group_size))
  base_row = int(kv_head_offset) * gqa
  out_per_gqa = []
  for gqa_idx in range(gqa):
    row = bitmap_2d[(base_row + gqa_idx) % H, :]
    out_per_gqa.append(_row_to_channel_indices(row))
  return out_per_gqa


def _remap_starc_physical_indices_to_attacc(indices,
                                            channel_len,
                                            cols_per_unit,
                                            n_units):
  cols_per_unit = max(1, int(cols_per_unit))
  n_units = max(1, int(n_units))
  tile_tokens = cols_per_unit * n_units
  out = []
  out_of_channel = 0
  max_input = -1
  max_output = -1

  for raw_idx in indices:
    idx = int(raw_idx)
    if idx < 0:
      continue
    max_input = max(max_input, idx)
    tile_base = (idx // tile_tokens) * tile_tokens
    local = idx % tile_tokens
    unit = local // cols_per_unit
    col = local % cols_per_unit
    mapped = tile_base + col * n_units + unit
    max_output = max(max_output, mapped)
    if mapped >= int(channel_len):
      out_of_channel += 1
    out.append(mapped)

  mapped_indices = sorted(set(out))
  stats = {
      'channel_len': int(channel_len),
      'cols_per_unit': int(cols_per_unit),
      'n_units': int(n_units),
      'tile_tokens': int(tile_tokens),
      'input_count': int(len(indices)),
      'output_count': int(len(mapped_indices)),
      'out_of_channel_count': int(out_of_channel),
      'max_input_index': int(max_input),
      'max_output_index': int(max_output),
  }
  return mapped_indices, stats


def _resolve_starc_bitmap_layout(layout,
                                 starc_mode,
                                 sparse_select_mode,
                                 bitmap_source_mode,
                                 bitmap_meta):
  layout = str(layout or 'auto').strip().lower()
  if layout not in ('auto', 'attacc', 'starc_physical'):
    raise ValueError(
        f"unsupported starc_bitmap_layout={layout}; "
        "expected one of auto, attacc, starc_physical")
  if not bool(starc_mode) or layout != 'auto':
    return layout
  if sparse_select_mode != 'bitmap':
    return 'attacc'
  if bitmap_source_mode != 'precomputed_bitmap':
    return 'attacc'

  bitmap_order = ''
  if bitmap_meta is not None:
    bitmap_order = str(bitmap_meta.get('bitmap_order', '')).lower()
  if any(token in bitmap_order for token in ('starc', 'physical', 'remapped')):
    return 'starc_physical'
  return 'starc_physical'


def _build_random_bitmap(num_heads, seq_len, chunk_tokens, selected_chunks,
                         random_state):
  """Generate [num_heads, seq_len] bool bitmap by randomly selecting
  selected_chunks chunks over the full seqlen.
  Same structure as _bitmap_from_scores output → use _build_bitmap_indices_for_channels
  for channel partitioning (unified with bitmap mode).
  """
  if np is None:
    raise RuntimeError("numpy is required for random sparse mode")
  total_chunks = max(1, math.ceil(seq_len / chunk_tokens))
  k = max(1, min(total_chunks, int(selected_chunks)))
  out = np.zeros((num_heads, seq_len), dtype=bool)
  for h in range(num_heads):
    if k >= total_chunks:
      picked = list(range(total_chunks))
    else:
      picked = sorted(random_state.sample(range(total_chunks), k))
    for c_idx in picked:
      s = c_idx * chunk_tokens
      e = min((c_idx + 1) * chunk_tokens, seq_len)
      out[h, s:e] = True
  return out


def _resolve_sparse_budget_tokens(seq_len,
                                  sparse_ratio=None,
                                  selected_chunks=None,
                                  chunk_tokens=None):
  if sparse_ratio is not None:
    ratio = float(sparse_ratio)
    if ratio > 0:
      return max(1, int(math.ceil(seq_len / ratio)))

  if selected_chunks is not None and chunk_tokens is not None:
    return max(1, int(selected_chunks) * int(chunk_tokens))

  return max(1, int(seq_len))


def _build_starc_random_bitmap(num_q_heads,
                               seq_len,
                               budget_tokens,
                               random_state,
                               block_tokens=16):
  """Generate STARC random bitmap [QH, S].

  STARC remapping semantics를 반영해 (row, col, pch/rank/bg) = (i, j, k)로 보고
  256i + 16j + k (j=0..15) 형태의 "col 16개 + fixed lane(k)" 블록 단위로
  선택한다. k는 row(i)마다 달라질 수 있으며, 전체 seqlen에 대해 고정되지 않는다.
  """
  if np is None:
    raise RuntimeError("numpy is required for random sparse mode")
  if random_state is None:
    raise ValueError("random_state is required for STARC random bitmap")

  block_tokens = max(1, int(block_tokens))
  seq_len = int(seq_len)
  budget_tokens = max(1, min(seq_len, int(budget_tokens)))

  # One row contains block_tokens cols and each col has block_tokens lanes.
  row_span = block_tokens * block_tokens
  candidate_groups = []
  n_rows = int(math.ceil(seq_len / row_span)) if seq_len > 0 else 0
  for row_idx in range(n_rows):
    row_base = row_idx * row_span
    row_end = min(seq_len, row_base + row_span)
    for lane in range(block_tokens):
      group = []
      for col_idx in range(block_tokens):
        tok = row_base + col_idx * block_tokens + lane
        if tok < row_end:
          group.append(tok)
      if len(group) > 0:
        candidate_groups.append(group)

  if len(candidate_groups) == 0:
    return np.zeros((int(num_q_heads), seq_len), dtype=bool)

  out = np.zeros((int(num_q_heads), seq_len), dtype=bool)
  for qh in range(int(num_q_heads)):
    group_order = candidate_groups[:]
    random_state.shuffle(group_order)

    remaining = budget_tokens
    selected_any = False
    for group in group_order:
      if remaining <= 0:
        break
      g_len = len(group)
      if remaining >= g_len:
        out[qh, group] = True
        remaining -= g_len

        selected_any = True

    # Keep (i, k) group atomic: if we could not fit any full group due to
    # tiny budget, still pick one full random group rather than partial tokens.
    if not selected_any and len(group_order) > 0:
      out[qh, group_order[0]] = True
  return out


def _flatten_bucket(obj):
  if isinstance(obj, list):
    for x in obj:
      for y in _flatten_bucket(x):
        yield y
  elif isinstance(obj, str):
    yield obj


def _count_cmds(cmds):
  counts = {
      'PIM_WR_GB': 0,
      'PIM_WR_OFT': 0,
      'PIM_MAC_AB': 0,
      'PIM_MAC_PB': 0,
      'PIM_MAC_PBK': 0,
      'PIM_MV_SB': 0,
      'PIM_MV_GB': 0,
      'PIM_SFM': 0,
      'PIM_BARRIER': 0,
      'TOTAL': 0,
  }
  for cmd in cmds:
    op = cmd.split()[0]
    if op not in counts:
      counts[op] = 0
    counts[op] += 1
    counts['TOTAL'] += 1
  return counts


def _count_bucket_list(bucket):
  return _count_cmds(list(_flatten_bucket(bucket)))


def _stage_counts(sparse_decode):
  if sparse_decode:
    return {
        'estimate': _count_cmds(
            list(_flatten_bucket([cmd_estimate_wrgb, cmd_estimate_mac,
                                  cmd_estimate_mvsb]))),
        'topk': _count_bucket_list(cmd_topk),
        'sparse_cluster': _count_cmds(
            list(_flatten_bucket([cmd_norm_mvgb, cmd_norm_mac, cmd_norm_mvsb,
                                  cmd_cos_mvgb, cmd_cos_mac, cmd_cos_mvsb]))),
        'sparse_score': _count_cmds(
            list(_flatten_bucket([cmd_score_wrgb, cmd_score_mac,
                                  cmd_score_mvsb]))),
        'sparse_softmax': _count_bucket_list(cmd_sfm),
        'sparse_context': _count_cmds(
            list(_flatten_bucket([cmd_context_mvgb, cmd_context_mac,
                                  cmd_context_mvsb]))),
    }
  return {
      'score': _count_cmds(
          list(_flatten_bucket([cmd_score_wrgb, cmd_score_mac, cmd_score_mvsb]))),
      'softmax': _count_bucket_list(cmd_sfm),
      'context': _count_cmds(
          list(_flatten_bucket([cmd_context_mvgb, cmd_context_mac,
                                cmd_context_mvsb]))),
  }


def Attention(L,
              key_addr,
              val_addr,
              itr,
              valid_channel=n_channel,
              do_estimate_topk=True,
              channel_lens=None,
              sparse_decode=False,
              sparse_chunk_tokens=16,
              sparse_estimate_dim=None,
              sparse_token_indices=None,
              sparse_row_override=False,
              sparse_col_override=False,
              sparse_pbr_window=8,
              oft_row_bits=3,
              oft_col_bits=3,
              oft_enable_bits=1,
              sparse_pbk_sched='phase',
              is_qk_dim64=False,
              starc_mode=False,
              starc_bitmap_layout='attacc',
              starc_mapping_stats=None,
              add_cluster=False,
              cluster_width=16,
              cluster_len_override=0,
              norm_addr=None,
              cluater_itr=16,
              cluster_collect=False):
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

  oft_row_bits = max(1, int(oft_row_bits))
  oft_col_bits = max(1, int(oft_col_bits))
  oft_enable_bits = max(1, int(oft_enable_bits))
  if sparse_row_override and sparse_pbr_window > (1 << oft_row_bits):
    raise ValueError("sparse_pbr_window exceeds the representable OFT row-offset range")

  cmd_estimate_wrgb.append([])
  cmd_estimate_mac.append([])
  cmd_estimate_mvsb.append([])
  cmd_topk.append([])
  cmd_score_wrgb.append([])
  cmd_score_mac.append([])
  cmd_score_mvsb.append([])
  cmd_sfm.append([])
  cmd_context_mvgb.append([])
  cmd_context_mac.append([])
  cmd_context_mvsb.append([])
  cmd_norm_mvgb.append([])
  cmd_norm_mac.append([])
  cmd_norm_mvsb.append([])
  cmd_cos_mvgb.append([])
  cmd_cos_mac.append([])
  cmd_cos_mvsb.append([])

  active_channels = [idx for idx, llen in enumerate(channel_lens) if llen > 0]
  valid_channels.append(len(active_channels))

  score_div = n_pch * n_rank * n_bg                   # 16
  context_cp_div = n_pch * n_rank * n_bg * n_mac      # 16 * 16 = 256
  context_mac_div = n_pch * n_rank * n_bg             # 16

  def _dense_steps(lens, div, channels):
    steps = {}
    for ch in channels:
      count = math.ceil(lens[ch] / div) if lens[ch] > 0 else 0
      steps[ch] = list(range(count)) if count > 0 else []
    return steps

  def _pack_addr(channel, pch=0, rank=0, bg=0, ba=0, row=0, col=0):
    return (channel * HBM_GS['ch'] + pch * HBM_GS['pch'] + rank * HBM_GS['rank'] +
            bg * HBM_GS['bg'] + ba * HBM_GS['ba'] + row * HBM_GS['row'] +
            col * HBM_GS['col'])

  def score_cpvec(addr_offset, head_dim, wrgb_bucket, channel_override=None):
    channels = active_channels if channel_override is None else channel_override
    for ba_idx in range(n_bank):
      for col_idx in range(max(1, math.ceil(head_dim / n_bank / n_mac))):
        for lch in channels:
          addr = addr_offset + lch * HBM_GS['ch'] + ba_idx * HBM_GS['ba'] + col_idx
          hex_addr = hex(addr)[2:]
          wrgb_bucket.append("PIM_WR_GB 0x{0:0>8}".format(hex_addr))


  # used for estimate, qk (chunk16, chunk1 extended, dense)
  def score_mac_by_steps(addr_offset, head_dim, steps_by_ch, mac_bucket, mvsb_bucket):
    if not steps_by_ch:
      return
    '''
    all_steps도 그 값들의 union을 그대로 sorted한 거라
    gen_trace_attacc_bank.py (line 430)
    for n_idx in all_steps는 실제 step id(예: 3, 57, 401)를 그대로 씀.
    '''


    step_sets = {ch: set(steps) for ch, steps in steps_by_ch.items()}
    last_step = {ch: (steps[-1] if len(steps) > 0 else -1)
                 for ch, steps in steps_by_ch.items()}
    all_steps = sorted(set().union(*step_sets.values())) if step_sets else []
    k_tiles = max(1, math.ceil(head_dim / n_bank / n_mac))    # 128/4/16=2 (qk), 64/4/16=1(estimate)

    for n_idx in all_steps:
      mac_bucket.append([])
      for k_idx in range(k_tiles):
        idx = k_idx + n_idx * 2       ## 128/4/16=2
        for lch in active_channels:
          if n_idx not in step_sets.get(lch, set()):
            continue
          addr = addr_offset + lch * HBM_GS['ch'] + idx * HBM_GS['col']
          hex_addr = hex(addr)[2:]
          mac_bucket[-1].append("PIM_MAC_AB 0x{0:0>8}".format(hex_addr))

      need_mvsb = False
      for lch in active_channels:
        if n_idx in step_sets.get(lch, set()) and (
            n_idx % 16 == 15 or n_idx == last_step.get(lch, -1)):
          need_mvsb = True
          break

      if need_mvsb:
        mvsb_bucket.append([])
        for bg_idx in range(n_bg):
          for rank in range(n_rank):
            for lch in active_channels:
              if not (n_idx in step_sets.get(lch, set()) and (
                  n_idx % 16 == 15 or n_idx == last_step.get(lch, -1))):
                continue
              bank_addr = (addr_offset + lch * HBM_GS['ch'] +
                           rank * HBM_GS['rank'] + bg_idx * HBM_GS['bg'])
              hex_addr = hex(bank_addr)[2:]
              mvsb_bucket[-1].append("PIM_MV_SB 0x{0:0>8}".format(hex_addr))

  def score_mac_by_steps_dim64(addr_offset, head_dim, steps_by_ch, mac_bucket, mvsb_bucket):

    # used for estimate (pbk+pbr+dim64)

    step_sets = {ch: set(steps) for ch, steps in steps_by_ch.items()}
    last_step = {ch: (steps[-1] if len(steps) > 0 else -1)
                 for ch, steps in steps_by_ch.items()}
    all_steps = sorted(set().union(*step_sets.values())) if step_sets else []
    k_tiles = max(1, math.ceil(head_dim / n_bank / n_mac))      # 64/4/16=1


    steps_per_row = 16


    for n_idx in all_steps:
      mac_bucket.append([])
      for k_idx in range(k_tiles):
        
        row_div = (n_idx % (2*steps_per_row)) // steps_per_row   # 0 or 1
        row_delta = -1 if row_div == 1 else 0
        col_delta = 1 if row_div == 1 else 0

        idx = k_idx + n_idx * 2 + col_delta + row_delta * steps_per_row * 2

        for lch in active_channels:
          if n_idx not in step_sets.get(lch, set()):
            continue
          addr = addr_offset + lch * HBM_GS['ch'] + idx * HBM_GS['col']
          hex_addr = hex(addr)[2:]
          mac_bucket[-1].append("PIM_MAC_AB 0x{0:0>8}".format(hex_addr))

      need_mvsb = False
      for lch in active_channels:
        if n_idx in step_sets.get(lch, set()) and (
            n_idx % 16 == 15 or n_idx == last_step.get(lch, -1)):
          need_mvsb = True
          break

      if need_mvsb:
        mvsb_bucket.append([])
        for bg_idx in range(n_bg):
          for rank in range(n_rank):
            for lch in active_channels:
              if not (n_idx in step_sets.get(lch, set()) and (
                  n_idx % 16 == 15 or n_idx == last_step.get(lch, -1))):
                continue
              bank_addr = (addr_offset + lch * HBM_GS['ch'] +
                           rank * HBM_GS['rank'] + bg_idx * HBM_GS['bg'])
              hex_addr = hex(bank_addr)[2:]
              mvsb_bucket[-1].append("PIM_MV_SB 0x{0:0>8}".format(hex_addr))





  def context_cpvec(addr_offset, lens, mvgb_bucket, channel_override=None):
    channels = active_channels if channel_override is None else channel_override
    context_cols = [math.ceil(llen / context_cp_div) if llen > 0 else 0
                    for llen in lens]
    for rank in range(n_rank):
      for bg_idx in range(n_bg):
        for lch in channels:
          for col_idx in range(context_cols[lch]):
            addr = (addr_offset + lch * HBM_GS['ch'] + rank * HBM_GS['rank'] +
                    bg_idx * HBM_GS['bg'] + col_idx)
            hex_addr = hex(addr)[2:]
            mvgb_bucket.append("PIM_MV_GB 0x{0:0>8}".format(hex_addr))

  # used for sv (chunk16, chunk1 extended, dense)
  def context_mac_by_steps(addr_offset,
                           head_dim,
                           steps_by_ch,
                           stride_k_steps,
                           mac_bucket,
                          mvsb_bucket):
    if stride_k_steps <= 0:
      return
    step_sets = {ch: set(steps) for ch, steps in steps_by_ch.items()}
    all_steps = sorted(set().union(*step_sets.values())) if step_sets else []
    selected_channels = [ch for ch in active_channels if len(step_sets.get(ch, set())) > 0]

    for n_idx in range(max(1, math.ceil(head_dim / (n_bank * n_mac)))):
      mac_bucket.append([])
      for k_idx in all_steps:
        idx = k_idx + n_idx * stride_k_steps
        for lch in active_channels:
          if k_idx not in step_sets.get(lch, set()):
            continue
          addr = addr_offset + lch * HBM_GS['ch'] + idx * HBM_GS['col']
          hex_addr = hex(addr)[2:]
          mac_bucket[-1].append("PIM_MAC_AB 0x{0:0>8}".format(hex_addr))

      mvsb_bucket.append([])
      for ba_idx in range(n_bank):
        for rank in range(n_rank):
          for lch in selected_channels:
            bank_addr = (addr_offset + lch * HBM_GS['ch'] +
                         rank * HBM_GS['rank'] + ba_idx * HBM_GS['ba'])
            hex_addr = hex(bank_addr)[2:]
            mvsb_bucket[-1].append("PIM_MV_SB 0x{0:0>8}".format(hex_addr))

  def pbk_mac_by_tokens(addr_offset,
                        token_indices_by_ch,
                        token_div,
                        head_dim,
                        mac_bucket,
                        mvsb_bucket,
                        use_pbr,
                        stage_kind,
                        is_qk_dim64=False,
                        stride_k_steps=None
                        ):
    if not token_indices_by_ch:
      return

    is_qk_dim64 = bool(is_qk_dim64)
    stage_kind = str(stage_kind).strip().lower()
    if stage_kind == 'score':
      stage = 'qk'
    elif stage_kind == 'context':
      stage = 'sv'
    else:
      raise ValueError(
          f"unsupported stage_kind for pbk_mac_by_tokens: {stage_kind}")

    token_div = max(1, int(token_div))
    pbr_window = max(1, int(sparse_pbr_window)) if use_pbr else 1
    sched_mode = sparse_pbk_sched
    if sched_mode == 'auto':
      sched_mode = 'phase'

    # attacc mapping unit = (pch, rank, bg) = 2 * 2 * 4 = 16
    n_units = max(1, int(n_pch * n_rank * n_bg))
    unit_map = []
    for pch_idx in range(n_pch):
      for rank_idx in range(n_rank):
        for bg_idx in range(n_bg):
          unit_map.append((pch_idx, rank_idx, bg_idx))
    k_tiles = max(1, math.ceil(head_dim / n_bank / n_mac))      ### 2


    if stage == 'qk' and is_qk_dim64:
      grid_cols = 16
    else:
      grid_cols = 8

    ch_unit_chunks = {}
    for lch in active_channels:
      toks = token_indices_by_ch[lch] if lch < len(token_indices_by_ch) else []
      if len(toks) == 0:
        continue
      unit_chunks = [[] for _ in range(n_units)]

      if stage == 'qk':
        if is_qk_dim64:
          steps_per_row = 16
          for t in toks:
            tok = int(t)
            step = int(tok // token_div)

            row_div = (step % (2 * steps_per_row)) // steps_per_row   # 0 or 1
            row_delta = 1 if row_div == 0 else -1 
            col_delta = -1 if row_div == 0 else 1

            for k_idx in range(k_tiles):

              idx = k_idx + step * k_tiles
              abs_row = idx // n_col
              abs_col = idx % n_col

              if (row_div +k_idx) % 2 == 0:
                unit = int(tok % n_units)

                unit_chunks[unit].append((abs_row, abs_col))

              else:
                unit = n_units - 1 - int(tok % n_units)

                unit_chunks[unit].append((abs_row+row_delta, abs_col+col_delta))


        else:
          for t in toks:
            tok = int(t)
            step = int(tok // token_div)
            unit = int(tok % n_units)
            for k_idx in range(k_tiles):
              idx = k_idx + step * k_tiles
              abs_row = idx // n_col
              abs_col = idx % n_col
              unit_chunks[unit].append((abs_row, abs_col))


      else:  # stage == 'sv'

        for t in toks:
          tok = int(t)
          step = int(tok // token_div)
          unit = int(tok % n_units)
          for k_idx in range(k_tiles):
            idx = step + k_idx * stride_k_steps
            abs_row = idx // n_col
            abs_col = idx % n_col
            unit_chunks[unit].append((abs_row, abs_col))





      for u in range(n_units):
        if len(unit_chunks[u]) > 0:
          unit_chunks[u] = sorted(set(unit_chunks[u]), key=lambda x: (x[0], x[1]))
      if any(len(unit_chunks[u]) > 0 for u in range(n_units)):
        ch_unit_chunks[lch] = unit_chunks

    if not ch_unit_chunks:
      return

    all_windows = set()
    for lch in ch_unit_chunks:
      for u in range(n_units):
        for abs_row, _ in ch_unit_chunks[lch][u]:
          all_windows.add(abs_row // pbr_window)
    if not all_windows:
      return

    def _schedule_channel(unit_chunks):
      schedule = []
      for win_id in sorted(all_windows):
        base_row = win_id * pbr_window
        win_hi = base_row + pbr_window
        queues = [[] for _ in range(n_units)]
        for u in range(n_units):
          for abs_row, abs_col in unit_chunks[u]:
            if base_row <= abs_row < win_hi:
              queues[u].append((abs_row, abs_col))
          queues[u].sort(key=lambda x: (x[0], x[1]))

        if sched_mode == 'phase':
          unit_row_cols = [{} for _ in range(n_units)]
          for u in range(n_units):
            for abs_row, abs_col in queues[u]:
              unit_row_cols[u].setdefault(abs_row, []).append(abs_col)

          while any(unit_row_cols[u] for u in range(n_units)):
            phase_rows = {}
            for u in range(n_units):
              if len(unit_row_cols[u]) == 0:
                continue
              best_row = max(unit_row_cols[u], key=lambda r: len(unit_row_cols[u][r]))
              phase_rows[u] = best_row

            if not phase_rows:
              break

            phase_dur = max(len(unit_row_cols[u][phase_rows[u]]) for u in phase_rows)
            for s in range(phase_dur):
              slot_offsets = [(-1, -1)] * n_units
              n_active = 0
              for u, row_sel in phase_rows.items():
                cols = unit_row_cols[u][row_sel]
                if s < len(cols):
                  slot_offsets[u] = (row_sel - base_row, cols[s])
                  n_active += 1
              if n_active > 0:
                schedule.append((base_row, n_active, slot_offsets))

            for u, row_sel in phase_rows.items():
              cols = unit_row_cols[u][row_sel]
              consumed = min(len(cols), phase_dur)
              remain = cols[consumed:]
              if remain:
                unit_row_cols[u][row_sel] = remain
              else:
                del unit_row_cols[u][row_sel]
        else:
          while any(queues[u] for u in range(n_units)):
            head_rows = {}
            for u in range(n_units):
              if len(queues[u]) > 0:
                row_head = queues[u][0][0]
                head_rows.setdefault(row_head, []).append(u)

            dominant_row = max(head_rows, key=lambda r: len(head_rows[r]))
            slot_offsets = [(-1, -1)] * n_units
            used = set()

            for u in head_rows[dominant_row]:
              abs_row, abs_col = queues[u].pop(0)
              slot_offsets[u] = (abs_row - base_row, abs_col)
              used.add(u)

            for u in range(n_units):
              if u in used:
                continue
              if len(queues[u]) > 0:
                abs_row, abs_col = queues[u].pop(0)
                slot_offsets[u] = (abs_row - base_row, abs_col)
                used.add(u)

            if len(used) > 0:
              schedule.append((base_row, len(used), slot_offsets))
      return schedule

    ch_schedules = {}
    for lch in sorted(ch_unit_chunks):
      schedule = _schedule_channel(ch_unit_chunks[lch])
      if len(schedule) == 0:
        continue
      abs_schedule = []
      for base_row, n_active, slot_offsets in schedule:
        abs_offsets = []
        for ro, c in slot_offsets:
          if ro >= 0:
            abs_offsets.append((base_row + ro, c))
          else:
            abs_offsets.append((-1, -1))
        abs_schedule.append((0, n_active, abs_offsets))
      ch_schedules[lch] = abs_schedule

    if not ch_schedules:
      return

    ch_n_slots = {ch: len(s) for ch, s in ch_schedules.items()}
    last_slot = {ch: (len(s) - 1) for ch, s in ch_schedules.items()}
    max_slots = max(ch_n_slots.values())
    n_grids = (max_slots + grid_cols - 1) // grid_cols
    mvsb_period = 32 if stage_kind == 'score' else 16

    prev_ch_rows = {}
    prev_ch_act = {}

    pending_score_pair = []
    pending_score_pair_slots = 0
    raw_context_mac_groups = []
    raw_context_mvsb_groups = []

    def _emit_score_mac_group(cmds):
      nonlocal pending_score_pair, pending_score_pair_slots
      if len(cmds) == 0:
        return
      pending_score_pair.extend(cmds)
      pending_score_pair_slots += 1
      if pending_score_pair_slots == 2:
        mac_bucket.append(pending_score_pair)
        pending_score_pair = []
        pending_score_pair_slots = 0

    def _flush_score_mac_group():
      nonlocal pending_score_pair, pending_score_pair_slots
      if pending_score_pair_slots > 0 and len(pending_score_pair) > 0:
        mac_bucket.append(pending_score_pair)
      pending_score_pair = []
      pending_score_pair_slots = 0

    def _rebucket_to_two_groups(raw_groups):
      if len(raw_groups) == 0:
        return []
      flat = []
      for group in raw_groups:
        flat.extend(group)
      if len(flat) == 0:
        return []
      if len(flat) == 1:
        return [flat[:], []]
      split = math.ceil(len(flat) / 2)
      return [flat[:split], flat[split:]]

    for grid_idx in range(n_grids):
      g_start = grid_idx * grid_cols
      g_end = min(g_start + grid_cols, max_slots)

      # Grid 단위 WR_OFT 오버헤드:
      # WR_OFT is modeled as 256-bit transfers of packed unit offsets.
      wr_cmds = []
      bits_per_slot = n_units * (oft_row_bits + oft_col_bits + oft_enable_bits)
      for lch in sorted(ch_schedules):
        active_slots = 0
        first_active_slot = None
        for slot in range(g_start, g_end):
          if slot >= ch_n_slots[lch]:
            continue
          _, _, slot_unit_offsets = ch_schedules[lch][slot]
          has_active = any(r >= 0 for r, _ in slot_unit_offsets)
          if has_active:
            active_slots += 1
            if first_active_slot is None:
              first_active_slot = slot
        if active_slots <= 0 or first_active_slot is None:
          continue

        _, _, slot_unit_offsets = ch_schedules[lch][first_active_slot]
        active_units = [(u, r, c) for u, (r, c) in enumerate(slot_unit_offsets) if r >= 0]
        row_counts = {}
        for _, r, _ in active_units:
          row_counts[r] = row_counts.get(r, 0) + 1
        dom_row = max(row_counts, key=row_counts.get)
        dom_candidates = [x for x in active_units if x[1] == dom_row]
        dom_u, _, dom_col = dom_candidates[0]
        dom_pch, dom_rank, dom_bg = unit_map[dom_u]
        oft_addr = _pack_addr(
            lch, pch=dom_pch, rank=dom_rank, bg=dom_bg, ba=0,
            row=dom_row, col=dom_col)

        wr_count = max(1, math.ceil(active_slots * bits_per_slot / 256))
        for _ in range(wr_count):
          wr_cmds.append("PIM_WR_OFT 0x{0:0>8}".format(hex(oft_addr)[2:]))
      if len(wr_cmds) > 0:
        if stage_kind == 'score':
          _flush_score_mac_group()
          mac_bucket.append(wr_cmds)
        else:
          raw_context_mac_groups.append(wr_cmds)

      # Grid 내 slot MACs를 이어서 발행한다.
      for slot in range(g_start, g_end):
        mac_cmds = []
        mvsb_targets = []
        for lch in sorted(ch_schedules):
          if slot >= ch_n_slots[lch]:
            continue

          base_row, _, slot_offs = ch_schedules[lch][slot]
          cur_unit_rows = tuple(
              base_row + ro if ro >= 0 else None
              for ro, _ in slot_offs
          )
          nbg = sum(1 for ro, _ in slot_offs if ro >= 0)
          if nbg <= 0:
            continue

          row_counts = {}
          for ro, _ in slot_offs:
            if ro >= 0:
              abs_r = base_row + ro
              row_counts[abs_r] = row_counts.get(abs_r, 0) + 1
          dom_row = max(row_counts, key=row_counts.get)

          prev_unit_rows = prev_ch_rows.get(lch)
          need_act = False
          if prev_unit_rows is None:
            need_act = True
          else:
            for u in range(len(cur_unit_rows)):
              cur_r = cur_unit_rows[u]
              if cur_r is None:
                continue
              if prev_unit_rows[u] != cur_r:
                need_act = True
                break

          if need_act:
            act_row = dom_row
            if lch in prev_ch_act and act_row == prev_ch_act[lch]:
              alt_row = None
              for ro, _ in slot_offs:
                if ro >= 0:
                  candidate = base_row + ro
                  if candidate != act_row:
                    alt_row = candidate
                    break
              if alt_row is not None:
                act_row = alt_row
              else:
                act_row = dom_row + 1
          else:
            act_row = prev_ch_act[lch]

          prev_ch_rows[lch] = cur_unit_rows
          prev_ch_act[lch] = act_row

          dom_unit = None
          dom_cnt = -1
          for u, (ro, _) in enumerate(slot_offs):
            if ro >= 0:
              r_abs = base_row + ro
              cnt = row_counts.get(r_abs, 0)
              if cnt > dom_cnt:
                dom_cnt = cnt
                dom_unit = u
          if dom_unit is None:
            dom_unit = 0
          dom_pch, dom_rank, dom_bg = unit_map[dom_unit]
          mac_addr = _pack_addr(
              lch, pch=dom_pch, rank=dom_rank, bg=dom_bg, ba=0, row=act_row, col=0)
          mac_cmds.append("PIM_MAC_PBK 0x{0:0>8} {1}".format(hex(mac_addr)[2:], nbg))

          if slot % mvsb_period == (mvsb_period - 1) or slot == last_slot[lch]:
            mvsb_targets.append(lch)

        if len(mac_cmds) > 0:
          if stage_kind == 'score':
            _emit_score_mac_group(mac_cmds)
          else:
            raw_context_mac_groups.append(mac_cmds)

        if len(mvsb_targets) > 0:
          mvsb_cmds = []
          for lch in sorted(set(mvsb_targets)):
            for rank_idx in range(n_rank):
              for bg_idx in range(n_bg):
                bank_addr = _pack_addr(
                    lch, pch=0, rank=rank_idx, bg=bg_idx, ba=0, row=0, col=0)
                mvsb_cmds.append("PIM_MV_SB 0x{0:0>8}".format(hex(bank_addr)[2:]))
          if stage_kind == 'score':
            mvsb_bucket.append(mvsb_cmds)
          else:
            raw_context_mvsb_groups.append(mvsb_cmds)

    if stage_kind == 'score':
      _flush_score_mac_group()
    else:
      mac_bucket.extend(_rebucket_to_two_groups(raw_context_mac_groups))
      mvsb_bucket.extend(_rebucket_to_two_groups(raw_context_mvsb_groups))

  def softmax(bucket, channel_override=None):
    channels = active_channels if channel_override is None else channel_override
    for lch in channels:
      addr = lch * HBM_GS['ch']
      hex_addr = hex(addr)[2:]
      bucket.append("PIM_SFM 0x{0:0>8}".format(hex_addr))

  cluster_L = int(cluster_len_override) if int(cluster_len_override) > 0 else int(L)
  if norm_addr is None:
    norm_addr = val_addr + (1 << 23)

  def cluster_norm_squre(addr_offset, cluster_len, cluster_width=16):
    del cluster_width
    for n_idx in range(math.ceil(cluster_len / n_pch / n_rank / n_bg)):
      cmd_norm_mac[itr].append([])
      for k_idx in range(math.ceil(dhead / n_bank / n_mac)):
        idx = k_idx + n_idx * math.ceil(dhead / n_bank / n_mac)
        for lch in range(math.ceil(valid_channel)):
          addr = addr_offset + lch * HBM_GS['ch'] + idx * HBM_GS['col']
          hex_addr = hex(addr)[2:]
          cmd_norm_mac[itr][-1].append("PIM_MAC_AB 0x{0:0>8}".format(hex_addr))

      if n_idx % 16 == 15 or n_idx == math.ceil(cluster_len / n_pch / n_rank / n_bg) - 1:
        cmd_norm_mvsb[itr].append([])
        for bg_idx in range(n_bg):
          for rank in range(n_rank):
            for lch in range(math.ceil(valid_channel)):
              bank_addr = (addr_offset + lch * HBM_GS['ch'] + rank * HBM_GS['rank'] +
                           bg_idx * HBM_GS['bg'])
              hex_addr = hex(bank_addr)[2:]
              cmd_norm_mvsb[itr][-1].append("PIM_MV_SB 0x{0:0>8}".format(hex_addr))

  def cluater_norm_divide(addr_offset, cluster_len, cluster_width=16):
    del cluster_width
    for rank in range(n_rank):
      for bg_idx in range(n_bg):
        for col_idx in range(math.ceil(cluster_len / (n_pch * n_rank * n_bg * n_mac))):
          for lch in range(math.ceil(valid_channel)):
            addr = (addr_offset + lch * HBM_GS['ch'] + rank * HBM_GS['rank'] +
                    bg_idx * HBM_GS['bg'] + col_idx)
            hex_addr = hex(addr)[2:]
            cmd_norm_mvgb[itr].append("PIM_MV_GB 0x{0:0>8}".format(hex_addr))

    for n_idx in range(math.ceil(cluster_len / n_pch / n_rank / n_bg)):
      cmd_norm_mac[itr].append([])
      for k_idx in range(math.ceil(dhead / n_bank / n_mac)):
        idx = k_idx + n_idx * math.ceil(dhead / n_bank / n_mac)
        for lch in range(math.ceil(valid_channel)):
          addr = addr_offset + lch * HBM_GS['ch'] + idx * HBM_GS['col']
          hex_addr = hex(addr)[2:]
          cmd_norm_mac[itr][-1].append("PIM_MAC_AB 0x{0:0>8}".format(hex_addr))

  def cluster_similar(addr_offset, cluster_len, cluster_width=64):
    del cluster_width
    for _ in range(cluater_itr):
      for n_idx in range(math.ceil((cluster_len * 4) / n_pch / n_rank / n_bg)):
        cmd_cos_mac[itr].append([])
        for k_idx in range(math.ceil(dhead / n_bank / n_mac)):
          idx = k_idx + n_idx * math.ceil(dhead / n_bank / n_mac)
          for lch in range(math.ceil(valid_channel)):
            addr = addr_offset + lch * HBM_GS['ch'] + idx * HBM_GS['col']
            hex_addr = hex(addr)[2:]
            cmd_cos_mac[itr][-1].append("PIM_MAC_AB 0x{0:0>8}".format(hex_addr))

        if n_idx % 16 == 15 or n_idx == math.ceil((cluster_len * 4) / n_pch / n_rank / n_bg) - 1:
          cmd_cos_mvsb[itr].append([])
          for bg_idx in range(n_bg):
            for rank in range(n_rank):
              for lch in range(math.ceil(valid_channel)):
                bank_addr = (addr_offset + lch * HBM_GS['ch'] + rank * HBM_GS['rank'] +
                             bg_idx * HBM_GS['bg'])
                hex_addr = hex(bank_addr)[2:]
                cmd_cos_mvsb[itr][-1].append("PIM_MV_SB 0x{0:0>8}".format(hex_addr))

  def cluster_update(addr_offset, cluster_len, cluster_width=16):
    K = math.ceil(cluster_len / max(1, int(cluster_width)))

    for _ in range(cluater_itr):
      for rank in range(n_rank):
        for bg_idx in range(n_bg):
          for col_idx in range(math.ceil(cluster_len / (n_pch * n_rank * n_bg * n_mac))):
            for lch in range(math.ceil(valid_channel)):
              addr = (addr_offset + lch * HBM_GS['ch'] + rank * HBM_GS['rank'] +
                      bg_idx * HBM_GS['bg'] + col_idx)
              hex_addr = hex(addr)[2:]
              cmd_cos_mvgb[itr].append("PIM_MV_GB 0x{0:0>8}".format(hex_addr))

      centroid_base = addr_offset + (1 << 22)
      n_centroid_rows = math.ceil(K / 16)
      cols_per_vec = math.ceil(dhead / (n_bank * n_mac))

      for row_idx in range(n_centroid_rows):
        row_off = row_idx * HBM_GS['row']
        for ba_idx in range(n_bank):
          for col_idx in range(cols_per_vec):
            for lch in range(math.ceil(valid_channel)):
              dst = (centroid_base + lch * HBM_GS['ch'] + ba_idx * HBM_GS['ba'] +
                     row_off + col_idx)
              hex_dst = hex(dst)[2:]
              cmd_cos_mvgb[itr].append("PIM_WR_GB 0x{0:0>8}".format(hex_dst))

  def cluster_remap(key_base, val_base, key_new_base, val_new_base, cluster_len):
    n_rows = math.ceil(cluster_len / 16)
    cols_per_vec = math.ceil(dhead / (n_bank * n_mac))

    for row_idx in range(n_rows):
      row_off = row_idx * HBM_GS['row']

      for ba_idx in range(n_bank):
        for col_idx in range(cols_per_vec):
          for lch in range(math.ceil(valid_channel)):
            src = key_base + lch * HBM_GS['ch'] + ba_idx * HBM_GS['ba'] + row_off + col_idx
            dst = key_new_base + lch * HBM_GS['ch'] + ba_idx * HBM_GS['ba'] + row_off + col_idx
            cmd_cos_mvgb[itr].append("PIM_MV_GB 0x{0:0>8}".format(hex(src)[2:]))
            cmd_cos_mvgb[itr].append("PIM_WR_GB 0x{0:0>8}".format(hex(dst)[2:]))

      for ba_idx in range(n_bank):
        for col_idx in range(cols_per_vec):
          for lch in range(math.ceil(valid_channel)):
            src = val_base + lch * HBM_GS['ch'] + ba_idx * HBM_GS['ba'] + row_off + col_idx
            dst = val_new_base + lch * HBM_GS['ch'] + ba_idx * HBM_GS['ba'] + row_off + col_idx
            cmd_cos_mvgb[itr].append("PIM_MV_GB 0x{0:0>8}".format(hex(src)[2:]))
            cmd_cos_mvgb[itr].append("PIM_WR_GB 0x{0:0>8}".format(hex(dst)[2:]))

  if sparse_decode:
    estimate_dim = int(sparse_estimate_dim) if sparse_estimate_dim is not None else dhead
    estimate_dim = max(1, min(estimate_dim, dhead))
    chunk_tokens = max(1, int(sparse_chunk_tokens))
    row_override = bool(sparse_row_override)
    col_override = bool(sparse_col_override)
    starc_mode = bool(starc_mode)
    if row_override and not col_override:
      raise ValueError(
          "sparse_row_override=1 with sparse_col_override=0 is not supported")
    use_pbk = col_override
    use_pbr = row_override and col_override
    qk_dim64 = bool(is_qk_dim64)

    sparse_lens = []
    chunk_counts = []
    if sparse_token_indices is None:
      raise ValueError(
          "sparse_decode=True requires sparse_token_indices built from "
          "bitmap/random selection")

    normalized_sparse_indices = []
    for ch in range(valid_channel):
      llen = channel_lens[ch]
      toks = sparse_token_indices[ch] if ch < len(sparse_token_indices) else []
      dedup = sorted(set(int(t) for t in toks if 0 <= int(t) < llen))
      normalized_sparse_indices.append(dedup)
      sparse_lens.append(len(dedup))
      if llen <= 0:
        chunk_counts.append(0)
      else:
        chunk_counts.append(max(1, math.ceil(llen / chunk_tokens)))

    sparse_active = [ch for ch in active_channels if sparse_lens[ch] > 0]

    score_sparse_indices = normalized_sparse_indices
    context_sparse_indices = normalized_sparse_indices
    if starc_mode and str(starc_bitmap_layout) == 'starc_physical':
      score_sparse_indices = []
      context_sparse_indices = []
      for ch in range(valid_channel):
        score_mapped, score_stats = _remap_starc_physical_indices_to_attacc(
            normalized_sparse_indices[ch],
            channel_lens[ch],
            cols_per_unit=16,
            n_units=score_div)
        context_mapped, context_stats = _remap_starc_physical_indices_to_attacc(
            normalized_sparse_indices[ch],
            channel_lens[ch],
            cols_per_unit=32,
            n_units=context_mac_div)
        score_sparse_indices.append(score_mapped)
        context_sparse_indices.append(context_mapped)
        if starc_mapping_stats is not None and len(normalized_sparse_indices[ch]) > 0:
          score_stats.update({
              'itr': int(itr),
              'channel': int(ch),
              'stage': 'score',
          })
          context_stats.update({
              'itr': int(itr),
              'channel': int(ch),
              'stage': 'context',
          })
          starc_mapping_stats.append(score_stats)
          starc_mapping_stats.append(context_stats)

    sparse_steps = {}
    for ch in sparse_active:
      sparse_steps[ch] = sorted(set(t // score_div for t in score_sparse_indices[ch]))

    context_steps = {}
    for ch in sparse_active:
      context_steps[ch] = sorted(set(t // context_mac_div for t in context_sparse_indices[ch]))
    context_stride = 0
    for ch in sparse_active:
      context_stride = max(context_stride, math.ceil(channel_lens[ch] / context_mac_div))
      if context_steps.get(ch):
        context_stride = max(context_stride, max(context_steps[ch]) + 1)
    context_stride = max(1, context_stride)

    if starc_mode:
      # 1) Token importance estimation + topk
      score_cpvec(key_addr, dhead, cmd_estimate_wrgb[itr])

      centroid_lens = [math.ceil(l / cluster_width) for l in channel_lens]

      estimate_steps = _dense_steps(centroid_lens, score_div, active_channels)
      score_mac_by_steps(key_addr,
                         dhead,
                         estimate_steps,
                         cmd_estimate_mac[itr],
                         cmd_estimate_mvsb[itr])
      topk_rounds = max(1, math.ceil(max(centroid_lens) / 16))
      for _ in range(topk_rounds):
        softmax(cmd_topk[itr])

      # 2) Optional cluster collect/remap
      if cluster_collect:
        cluster_norm_squre(norm_addr, cluster_L, cluster_width)
        cluater_norm_divide(norm_addr, cluster_L, cluster_width)
        cluster_similar(norm_addr, cluster_L, cluster_width)
        cluster_update(norm_addr, cluster_L, cluster_width)

        key_new_addr = norm_addr + (1 << 23)
        val_new_addr = key_new_addr + (1 << 23)
        cluster_remap(key_addr, val_addr, key_new_addr, val_new_addr, cluster_L)

      # 3) Sparse QK
      score_cpvec(key_addr, dhead, cmd_score_wrgb[itr], channel_override=sparse_active)
      score_mac_by_steps(key_addr,
                          dhead,
                          sparse_steps,
                          cmd_score_mac[itr],
                          cmd_score_mvsb[itr])

      # 4) Sparse Softmax
      softmax(cmd_sfm[itr], channel_override=sparse_active)

      # 5) Sparse SV
      context_cpvec(val_addr,
                    sparse_lens,
                    cmd_context_mvgb[itr],
                    channel_override=sparse_active)
      context_mac_by_steps(val_addr,
                            dhead,
                            context_steps,
                            context_stride,
                            cmd_context_mac[itr],
                            cmd_context_mvsb[itr])
    else:
      # 1) Token importance estimation + topk (scope-controlled)
      if do_estimate_topk:
        score_cpvec(key_addr, estimate_dim, cmd_estimate_wrgb[itr])
        estimate_steps = _dense_steps(channel_lens, score_div, active_channels)

        if use_pbk and qk_dim64:
          score_mac_by_steps_dim64(key_addr,
                                   estimate_dim,
                                   estimate_steps,
                                   cmd_estimate_mac[itr],
                                   cmd_estimate_mvsb[itr])
        else:
          score_mac_by_steps(key_addr,
                             estimate_dim,
                             estimate_steps,
                             cmd_estimate_mac[itr],
                             cmd_estimate_mvsb[itr])

        topk_rounds = max(1, math.ceil(max(chunk_counts) / 16)) if chunk_counts else 1
        for _ in range(topk_rounds):
          softmax(cmd_topk[itr])


      # 3) Sparse QK
      score_cpvec(key_addr, dhead, cmd_score_wrgb[itr], channel_override=sparse_active)
      if use_pbk:
        pbk_mac_by_tokens(key_addr,
                          normalized_sparse_indices,
                          score_div,
                          dhead,
                          cmd_score_mac[itr],
                          cmd_score_mvsb[itr],
                          use_pbr=use_pbr,
                          stage_kind='score',
                          is_qk_dim64=qk_dim64)
      else:
        score_mac_by_steps(key_addr,
                           dhead,
                           sparse_steps,
                           cmd_score_mac[itr],
                           cmd_score_mvsb[itr])

      # 4) Sparse Softmax
      softmax(cmd_sfm[itr], channel_override=sparse_active)

      # 5) Sparse SV
      context_cpvec(val_addr,
                    sparse_lens,
                    cmd_context_mvgb[itr],
                    channel_override=sparse_active)
      if use_pbk:
        pbk_mac_by_tokens(val_addr,
                          normalized_sparse_indices,
                          context_mac_div,
                          dhead,
                          cmd_context_mac[itr],
                          cmd_context_mvsb[itr],
                          use_pbr=use_pbr,
                          stage_kind='context',
                          is_qk_dim64=qk_dim64,
                          stride_k_steps=context_stride)
      else:
        context_mac_by_steps(val_addr,
                             dhead,
                             context_steps,
                             context_stride,
                             cmd_context_mac[itr],
                             cmd_context_mvsb[itr])
    return


  ######################### Dense path (legacy) #########################
  score_cpvec(key_addr, dhead, cmd_score_wrgb[itr])

  dense_score_steps = _dense_steps(channel_lens, score_div, active_channels)
  score_mac_by_steps(key_addr,
                     dhead,
                     dense_score_steps,
                     cmd_score_mac[itr],
                     cmd_score_mvsb[itr])

  softmax(cmd_sfm[itr])

  context_cpvec(val_addr, channel_lens, cmd_context_mvgb[itr])

  dense_context_steps = _dense_steps(channel_lens, context_mac_div, active_channels)
  dense_stride = max(1, max([math.ceil(channel_lens[ch] / context_mac_div)
                             for ch in active_channels], default=0))
  context_mac_by_steps(val_addr,
                       dhead,
                       dense_context_steps,
                       dense_stride,
                       cmd_context_mac[itr],
                       cmd_context_mvsb[itr])


def run_attention(dhead,
                  num_kv_heads,       # num_kv_heads_per_hbm (서로 다른 batch 포함)
                  gqa_group_size,
                  L,
                  window_size,
                  trace_file_name,
                  sparse_decode=False,
                  sparse_chunk_tokens=16,
                  sparse_selected_chunks=1,
                  sparse_estimate_dim=64,
                  sparse_bitmap_path=None,
                  sparse_threshold_path=None,
                  sparse_ratio=None,
                  sparse_select_mode='random',
                  sparse_random_seed=0,
                  sparse_kv_head_offset=0,
                  sparse_estimate_topk_scope='kv_group',
                  sparse_row_override=False,
                  sparse_col_override=False,
                  sparse_pbr_window=8,
                  oft_row_bits=3,
                  oft_col_bits=3,
                  oft_enable_bits=1,
                  sparse_pbk_sched='phase',
                  is_qk_dim64=False,
                  starc_mode=False,
                  starc_bitmap_layout='auto',
                  add_cluster=False,
                  cluster_width=16,
                  cluster_len_override=0,
                  cluster_amortize_tokens=1,
                  stage_meta_out=None):
  L = int(L)
  window_size = max(1, int(window_size))
  starc_mode = bool(starc_mode)
  if starc_mode and L > window_size:
    starc_align = 512
    if window_size >= starc_align:
      aligned_window_size = (window_size // starc_align) * starc_align
      aligned_window_size = max(starc_align, aligned_window_size)
      if aligned_window_size != window_size:
        print(
            "STARC window alignment: "
            f"window_size {window_size} -> {aligned_window_size} "
            f"(align={starc_align})")
        window_size = aligned_window_size
  partition_tokens = L if L <= window_size else window_size
  partition_size = max(
      1, math.ceil(partition_tokens * dhead / (n_pch * n_rank * n_bg * n_bank)))
  v_offset = pow(2, 23)
  norm_offset = pow(2, 23)
  cluster_width = max(1, int(cluster_width))
  if starc_mode:
    if bool(sparse_row_override) or bool(sparse_col_override) or bool(is_qk_dim64):
      raise ValueError(
          "starc_mode requires sparse_row_override=0, sparse_col_override=0, "
          "and is_qk_dim64=0 to keep mode paths isolated")

  cmd_list_reset()
  cluster_collect_indices = []

  bitmap_2d = None
  thresholds_1d = None
  threshold_meta = None
  bitmap_meta = None
  bitmap_source_mode = None
  random_bitmap_2d = None
  resolved_starc_bitmap_layout = 'attacc'
  starc_mapping_stats = []
  effective_sparse_select_mode = 'disabled'
  if not sparse_decode:
    pass
  else:
    if sparse_estimate_topk_scope not in ("kv_group", "qhead"):
      raise ValueError(
          f"Unsupported sparse_estimate_topk_scope={sparse_estimate_topk_scope}. "
          "Use one of: kv_group, qhead")
    effective_sparse_select_mode = sparse_select_mode
    if effective_sparse_select_mode not in ("bitmap", "random"):
      raise ValueError(
          f"Unsupported sparse_select_mode={sparse_select_mode}. "
          "Use one of: bitmap, random")
    if effective_sparse_select_mode == 'bitmap' and not sparse_bitmap_path:
      raise ValueError(
          "sparse_select_mode=bitmap requires --sparse_bitmap_path")

  random_state = None
  if sparse_decode and effective_sparse_select_mode == 'random':
    random_state = random.Random(int(sparse_random_seed))

  if sparse_decode and effective_sparse_select_mode == 'bitmap':
    bitmap_2d, bitmap_meta = _load_precomputed_bitmap(sparse_bitmap_path)
    if bitmap_2d is not None:
      bitmap_source_mode = 'precomputed_bitmap'
      if bitmap_2d.shape[1] != int(L):
        print(
            "[WARN] precomputed bitmap seq_len mismatch: "
            f"bitmap={bitmap_2d.shape[1]}, expected={L}. "
            "Proceeding with provided bitmap window coverage.")
      if bitmap_meta is not None and 'chunk_tokens' in bitmap_meta:
        meta_chunk = int(bitmap_meta['chunk_tokens'])
        if meta_chunk != int(sparse_chunk_tokens):
          print(
              "[WARN] precomputed bitmap chunk_tokens mismatch: "
              f"bitmap={meta_chunk}, expected={sparse_chunk_tokens}. "
              "Proceeding with provided bitmap.")
    else:
      bitmap_source_mode = 'scores_plus_threshold'
      scores = _load_sparse_scores(sparse_bitmap_path)
      if not sparse_threshold_path:
        raise ValueError(
            "token_scores bitmap mode requires --sparse_threshold_path; "
            "or provide NPZ with key 'bitmap'")
      thresholds_1d, threshold_meta = _load_sparse_thresholds(
          sparse_threshold_path,
          expected_heads=scores.shape[0],
          expected_seq_len=scores.shape[1],
          expected_chunk_tokens=sparse_chunk_tokens,
          expected_sparse_ratio=sparse_ratio,
          expected_source_npz=sparse_bitmap_path)
      bitmap_2d = _bitmap_from_scores(scores, thresholds_1d, sparse_chunk_tokens)

  if sparse_decode and effective_sparse_select_mode == 'random':
    if starc_mode:
      budget_tokens = _resolve_sparse_budget_tokens(
          L,
          sparse_ratio=sparse_ratio,
          selected_chunks=sparse_selected_chunks,
          chunk_tokens=sparse_chunk_tokens)
      num_q_heads = max(1, int(num_kv_heads) * int(gqa_group_size))
      random_bitmap_2d = _build_starc_random_bitmap(
          num_q_heads,
          L,
          budget_tokens,
          random_state,
          block_tokens=16)
    else:
      random_bitmap_2d = _build_random_bitmap(
          num_kv_heads, L, sparse_chunk_tokens, sparse_selected_chunks,
          random_state)

  resolved_starc_bitmap_layout = _resolve_starc_bitmap_layout(
      starc_bitmap_layout,
      starc_mode,
      effective_sparse_select_mode,
      bitmap_source_mode,
      bitmap_meta)
  if starc_mode:
    print(f"STARC bitmap layout: {resolved_starc_bitmap_layout}")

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
      norm_addr = val_addr + norm_offset
      channel_lens = [L] * valid_channel
      sparse_token_indices = None
      if sparse_decode:
        channel_windows = [(0, 0, channel_lens[ch])
                           for ch in range(valid_channel)]
        active_bitmap = (bitmap_2d if effective_sparse_select_mode == 'bitmap'
                         else random_bitmap_2d)
        bitmap_indices = _build_bitmap_indices_for_channels(
            active_bitmap,
            channel_windows,
            sparse_kv_head_offset,
            starc_mode=starc_mode,
            gqa_group_size=gqa_group_size)
        if starc_mode:
          sparse_token_indices = bitmap_indices[gqa_idx % len(bitmap_indices)]
        else:
          sparse_token_indices = bitmap_indices

      Attention(L,
                key_addr,
                val_addr,
                itr,
                valid_channel=valid_channel,
                do_estimate_topk=(sparse_estimate_topk_scope == "qhead" or gqa_idx == 0),
                channel_lens=channel_lens,
                sparse_decode=sparse_decode,
                sparse_chunk_tokens=sparse_chunk_tokens,
                sparse_estimate_dim=sparse_estimate_dim,
                sparse_token_indices=sparse_token_indices,
                sparse_row_override=sparse_row_override,
                sparse_col_override=sparse_col_override,
                sparse_pbr_window=sparse_pbr_window,
                oft_row_bits=oft_row_bits,
                oft_col_bits=oft_col_bits,
                oft_enable_bits=oft_enable_bits,
                sparse_pbk_sched=sparse_pbk_sched,
                is_qk_dim64=is_qk_dim64,
                starc_mode=starc_mode,
                starc_bitmap_layout=resolved_starc_bitmap_layout,
                starc_mapping_stats=starc_mapping_stats,
                add_cluster=add_cluster,
                cluster_width=cluster_width,
                cluster_len_override=cluster_len_override,
                norm_addr=norm_addr,
                cluater_itr=16,
                cluster_collect=(starc_mode and add_cluster and gqa_idx == 0))
      if starc_mode and add_cluster and gqa_idx == 0:
        cluster_collect_indices.append(itr)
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

    channel_windows = []
    for h in range(num_kv_heads):
      for w in range(full_windows_per_head):
        channel_windows.append((h, w * window_size, window_size))
      if tail_len > 0:
        channel_windows.append((h, full_windows_per_head * window_size, tail_len))

    channel_windows = channel_windows[:num_kv_windows_per_hbm]
    channel_lens = [w[2] for w in channel_windows]

    valid_channel = len(channel_lens)
    print(f"Window-aware mode: L={L}, window_size={window_size}")
    print(f"  windows_per_shard={windows_per_shard:.4f}")
    print(f"  num_kv_heads={num_kv_heads}, num_kv_windows_per_hbm={num_kv_windows_per_hbm}")
    print(f"  full_windows_per_head={full_windows_per_head}, tail_len={tail_len}")
    print(f"  gqa_group_size={gqa_group_size}, num_itr={num_itr}")

    for itr in range(num_itr):
      kv_round = itr // gqa_group_size
      gqa_idx = itr % gqa_group_size

      key_addr = kv_round * partition_size
      val_addr = key_addr + v_offset
      norm_addr = val_addr + norm_offset

      sparse_token_indices = None
      if sparse_decode:
        active_bitmap = (bitmap_2d if effective_sparse_select_mode == 'bitmap'
                         else random_bitmap_2d)
        bitmap_indices = _build_bitmap_indices_for_channels(
            active_bitmap,
            channel_windows,
            sparse_kv_head_offset,
            starc_mode=starc_mode,
            gqa_group_size=gqa_group_size)
        if starc_mode:
          sparse_token_indices = bitmap_indices[gqa_idx % len(bitmap_indices)]
        else:
          sparse_token_indices = bitmap_indices

      Attention(window_size,
                key_addr,
                val_addr,
                itr,
                valid_channel=valid_channel,
                do_estimate_topk=(sparse_estimate_topk_scope == "qhead" or gqa_idx == 0),
                channel_lens=channel_lens,
                sparse_decode=sparse_decode,
                sparse_chunk_tokens=sparse_chunk_tokens,
                sparse_estimate_dim=sparse_estimate_dim,
                sparse_token_indices=sparse_token_indices,
                sparse_row_override=sparse_row_override,
                sparse_col_override=sparse_col_override,
                sparse_pbr_window=sparse_pbr_window,
                oft_row_bits=oft_row_bits,
                oft_col_bits=oft_col_bits,
                oft_enable_bits=oft_enable_bits,
                sparse_pbk_sched=sparse_pbk_sched,
                is_qk_dim64=is_qk_dim64,
                starc_mode=starc_mode,
                starc_bitmap_layout=resolved_starc_bitmap_layout,
                starc_mapping_stats=starc_mapping_stats,
                add_cluster=add_cluster,
                cluster_width=cluster_width,
                cluster_len_override=cluster_len_override,
                norm_addr=norm_addr,
                cluater_itr=16,
                cluster_collect=(starc_mode and add_cluster and gqa_idx == 0))
      if starc_mode and add_cluster and gqa_idx == 0:
        cluster_collect_indices.append(itr)

  ##-- Overlapping Commands --##
  barrier = []
  for lch in range(n_channel):
    addr = lch * HBM_GS['ch']
    hex_addr = hex(addr)[2:]
    barrier.append("PIM_BARRIER 0x{0:0>8}".format(hex_addr))

  def score_group_len(mac_groups, mvsb_groups):
    mac_steps = math.ceil(len(mac_groups) / 16) if len(mac_groups) > 0 else 0
    return max(mac_steps, len(mvsb_groups))

  total_cmd = []
  total_stage_tags = []

  def emit_cmds(cmds, stage):
    if not cmds:
      return
    total_cmd.extend(cmds)
    total_stage_tags.extend([stage] * len(cmds))

  def emit_one(cmd, stage):
    total_cmd.append(cmd)
    total_stage_tags.append(stage)

  def emit_barrier():
    emit_cmds(barrier, "barrier")

  if sparse_decode:
    def emit_sparse_cluster_once(idx):
      if idx is None or idx < 0:
        return
      if idx >= len(cmd_norm_mac):
        return

      has_cluster_cmd = any([
          len(cmd_norm_mvgb[idx]) > 0,
          len(cmd_norm_mac[idx]) > 0,
          len(cmd_norm_mvsb[idx]) > 0,
          len(cmd_cos_mvgb[idx]) > 0,
          len(cmd_cos_mac[idx]) > 0,
          len(cmd_cos_mvsb[idx]) > 0,
      ])
      if not has_cluster_cmd:
        return

      emit_barrier()
      emit_cmds(cmd_norm_mvgb[idx], "sparse_cluster")
      for group in cmd_norm_mac[idx]:
        emit_cmds(group, "sparse_cluster")
      for group in cmd_norm_mvsb[idx]:
        emit_cmds(group, "sparse_cluster")

      emit_barrier()
      emit_cmds(cmd_cos_mvgb[idx], "sparse_cluster")
      for group in cmd_cos_mac[idx]:
        emit_cmds(group, "sparse_cluster")
      for group in cmd_cos_mvsb[idx]:
        emit_cmds(group, "sparse_cluster")
      emit_barrier()

    def emit_score_loop(wrgb_cmds,
                        mac_groups,
                        mvsb_groups,
                        wrgb_stage,
                        mac_stage,
                        mvsb_stage,
                        sfm_cmds=None,
                        sfm_stage=None,
                        spread_wrgb_cmds=None,
                        spread_wrgb_stage=None,
                        spread_mvgb_cmds=None,
                        spread_mvgb_stage=None):
      if (len(wrgb_cmds) == 0 and len(mac_groups) == 0 and len(mvsb_groups) == 0 and
          not sfm_cmds and not spread_wrgb_cmds and not spread_mvgb_cmds):
        return

      emit_cmds(wrgb_cmds, wrgb_stage)
      emit_barrier()

      length = score_group_len(mac_groups, mvsb_groups)
      for j in range(0, length + 1):
        if not j == length:
          stride = 16
          for k in range(stride):
            idx = j * stride + k
            if idx >= len(mac_groups):
              break
            emit_cmds(mac_groups[idx], mac_stage)

        if not j == 0:
          if (j - 1) < len(mvsb_groups):
            emit_cmds(mvsb_groups[j - 1], mvsb_stage)

        if sfm_cmds is not None and j == 0:
          emit_cmds(sfm_cmds, sfm_stage)

        if spread_wrgb_cmds is not None:
          if length <= 0 and j == 0:
            emit_cmds(spread_wrgb_cmds, spread_wrgb_stage)
          elif not j == length:
            stride = _spread_stride(len(spread_wrgb_cmds), length)
            for k in range(stride):
              wrgb_idx = j * stride + k
              if wrgb_idx >= len(spread_wrgb_cmds):
                break
              emit_one(spread_wrgb_cmds[wrgb_idx], spread_wrgb_stage)

        if spread_mvgb_cmds is not None:
          if length <= 0 and j == 0:
            emit_cmds(spread_mvgb_cmds, spread_mvgb_stage)
          elif not j == length:
            mvgb_steps = max(1, math.ceil(length / 2)) if length > 0 else 0
            if mvgb_steps > 0:
              start_j = length - mvgb_steps
              if j >= start_j:
                phase_j = j - start_j
                stride = _spread_stride(len(spread_mvgb_cmds), mvgb_steps)
                for k in range(stride):
                  mvgb_idx = phase_j * stride + k
                  if mvgb_idx >= len(spread_mvgb_cmds):
                    break
                  emit_one(spread_mvgb_cmds[mvgb_idx], spread_mvgb_stage)

        if not j == length:
          emit_barrier()

    def emit_context_loop(mac_groups,
                          mvsb_groups,
                          mac_stage,
                          mvsb_stage,
                          sfm_cmds=None,
                          sfm_stage=None,
                          spread_mvgb_cmds=None,
                          spread_mvgb_stage=None):
      length = max(len(mac_groups), len(mvsb_groups))
      for j in range(0, length + 1):
        if not j == length:
          if j < len(mac_groups):
            emit_cmds(mac_groups[j], mac_stage)

        if not j == 0:
          if (j - 1) < len(mvsb_groups):
            emit_cmds(mvsb_groups[j - 1], mvsb_stage)

        if sfm_cmds is not None and j == 0:
          emit_cmds(sfm_cmds, sfm_stage)

        if spread_mvgb_cmds is not None and not j == length:
          mvgb_steps = max(1, math.ceil(length / 2)) if length > 0 else 0
          if mvgb_steps > 0:
            start_j = length - mvgb_steps
            if j >= start_j:
              phase_j = j - start_j
              stride = _spread_stride(len(spread_mvgb_cmds), mvgb_steps)
              for k in range(stride):
                mvgb_idx = phase_j * stride + k
                if mvgb_idx >= len(spread_mvgb_cmds):
                  break
                emit_one(spread_mvgb_cmds[mvgb_idx], spread_mvgb_stage)

        if not j == length:
          emit_barrier()

    for i in range(0, num_itr - 1, 2):
      # Block 1) estimate(h0) + WRGB estimate(h1) spread
      emit_score_loop(cmd_estimate_wrgb[i],
                      cmd_estimate_mac[i],
                      cmd_estimate_mvsb[i],
                      wrgb_stage="estimate",
                      mac_stage="estimate",
                      mvsb_stage="estimate",
                      spread_wrgb_cmds=cmd_estimate_wrgb[i + 1],
                      spread_wrgb_stage="estimate")

      # Block 2) estimate(h1) + topk(h0) + WRGB sparse score(h0) spread
      emit_score_loop([],
                      cmd_estimate_mac[i + 1],
                      cmd_estimate_mvsb[i + 1],
                      wrgb_stage="estimate",
                      mac_stage="estimate",
                      mvsb_stage="estimate",
                      sfm_cmds=cmd_topk[i],
                      sfm_stage="topk",
                      spread_wrgb_cmds=cmd_score_wrgb[i],
                      spread_wrgb_stage="score")

      # Block 3) sparse score(h0) + topk(h1) + WRGB sparse score(h1) spread
      emit_score_loop([],
                      cmd_score_mac[i],
                      cmd_score_mvsb[i],
                      wrgb_stage="score",
                      mac_stage="score",
                      mvsb_stage="score",
                      sfm_cmds=cmd_topk[i + 1],
                      sfm_stage="topk",
                      spread_wrgb_cmds=cmd_score_wrgb[i + 1],
                      spread_wrgb_stage="score")

      # Block 4) sparse score(h1) + sparse softmax(h0) + MVGB sparse context(h0) spread
      emit_score_loop([],
                      cmd_score_mac[i + 1],
                      cmd_score_mvsb[i + 1],
                      wrgb_stage="score",
                      mac_stage="score",
                      mvsb_stage="score",
                      sfm_cmds=cmd_sfm[i],
                      sfm_stage="softmax",
                      spread_mvgb_cmds=cmd_context_mvgb[i],
                      spread_mvgb_stage="context")

      # Block 5) sparse context(h0) + sparse softmax(h1) + MVGB sparse context(h1) spread
      emit_context_loop(cmd_context_mac[i],
                        cmd_context_mvsb[i],
                        mac_stage="context",
                        mvsb_stage="context",
                        sfm_cmds=cmd_sfm[i + 1],
                        sfm_stage="softmax",
                        spread_mvgb_cmds=cmd_context_mvgb[i + 1],
                        spread_mvgb_stage="context")

      # Block 6) sparse context(h1) drain
      emit_context_loop(cmd_context_mac[i + 1],
                        cmd_context_mvsb[i + 1],
                        mac_stage="context",
                        mvsb_stage="context")

    if num_itr % 2 != 0:
      i = num_itr - 1
      emit_score_loop(cmd_estimate_wrgb[i],
                      cmd_estimate_mac[i],
                      cmd_estimate_mvsb[i],
                      wrgb_stage="estimate",
                      mac_stage="estimate",
                      mvsb_stage="estimate")

      emit_cmds(cmd_topk[i], "topk")

      emit_score_loop(cmd_score_wrgb[i],
                      cmd_score_mac[i],
                      cmd_score_mvsb[i],
                      wrgb_stage="score",
                      mac_stage="score",
                      mvsb_stage="score")

      emit_cmds(cmd_sfm[i], "softmax")
      emit_cmds(cmd_context_mvgb[i], "context")
      emit_barrier()

      emit_context_loop(cmd_context_mac[i],
                        cmd_context_mvsb[i],
                        mac_stage="context",
                        mvsb_stage="context")

    if starc_mode and add_cluster:
      for cluster_idx in cluster_collect_indices:
        emit_sparse_cluster_once(cluster_idx)

  else:
    def score_group_len_legacy(idx):
      return len(cmd_score_mvsb[idx]) if len(cmd_score_mvsb[idx]) > 0 else 0

    for i in range(0, num_itr -1, 2):

      # Head0: Score
        ## WRGB
      emit_cmds(cmd_score_wrgb[i], "score")
        ## dummy MAC
      if i == 0 and len(cmd_score_mac[i]) > 0:
        dummy_cnt = min(valid_channels[i], len(cmd_score_mac[i][0]))
        for j in range(dummy_cnt):
          emit_one(cmd_score_mac[i][0][j], "score")
        ## BARRIER
      emit_barrier()

      length = max(score_group_len_legacy(i), score_group_len_legacy(i + 1))
      for j in range(0, length+1):
        ## MAC (Head0)
        if not j == length:
          stride = 16
          for k in range(stride):
            if (j*stride+k) >= len(cmd_score_mac[i]):
              break
            emit_cmds(cmd_score_mac[i][j*stride+k], "score")
        ## MVSB (Head0)
        if not j == 0:
          if (j - 1) < len(cmd_score_mvsb[i]):
            emit_cmds(cmd_score_mvsb[i][j-1], "score")
        ## WRGB (Head1)
        if not j == length:
          stride = _spread_stride(len(cmd_score_wrgb[i + 1]), length)
          for k in range(stride):
            if (j*stride+k) >= len(cmd_score_wrgb[i+1]):
              break
            emit_one(cmd_score_wrgb[i+1][j*stride + k], "score")
        ## BARRIER
        if not j == length:
          emit_barrier()

      # Head0: SoftMax, Head1: Score
      for j in range(0, length+1):
        ## MAC (Head1)
        if not j == length:
          stride = 16
          for k in range(stride):
            if (j*stride+k) >= len(cmd_score_mac[i+1]):
              break
            emit_cmds(cmd_score_mac[i+1][j*stride+k], "score")
        ## MVSB (Head1)
        if not j == 0:
          if (j - 1) < len(cmd_score_mvsb[i + 1]):
            emit_cmds(cmd_score_mvsb[i+1][j-1], "score")
        ## SFM (Head0)
        if j == 0:
          emit_cmds(cmd_sfm[i], "softmax")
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
              emit_one(cmd_context_mvgb[i][mvgb_idx], "context")
        ## BARRIER
        if not j == length:
          emit_barrier()

      # Head0: Context, Head1: Softmax
      length = max(len(cmd_context_mac[i]), len(cmd_context_mac[i + 1]))
      for j in range(0, length+1):
        ## MAC (Head0)
        if not j == length:
          if j < len(cmd_context_mac[i]):
            emit_cmds(cmd_context_mac[i][j], "context")
        ## MVSB (Head0)
        if not j == 0:
          if (j - 1) < len(cmd_context_mvsb[i]):
            emit_cmds(cmd_context_mvsb[i][j-1], "context")
        ## SFM (Head1)
        if j == 0:
          emit_cmds(cmd_sfm[i+1], "softmax")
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
              emit_one(cmd_context_mvgb[i + 1][mvgb_idx], "context")
        ## BARRIER
        if not j == length:
          emit_barrier()

      # Head1: Context
      length = len(cmd_context_mac[i + 1])
      for j in range(0, length+1):
        ## MAC (Head0)
        if not j == length:
          if j < len(cmd_context_mac[i + 1]):
            emit_cmds(cmd_context_mac[i + 1][j], "context")
        ## MVSB (Head0)
        if not j == 0:
          if (j - 1) < len(cmd_context_mvsb[i + 1]):
            emit_cmds(cmd_context_mvsb[i + 1][j-1], "context")
        ## BARRIER
        if not j == length:
          emit_barrier()


    if num_itr % 2 != 0:
      i = num_itr - 1

      # Score
        ## WRGB
      emit_cmds(cmd_score_wrgb[i], "score")
        ## BARRIER
      emit_barrier()

      length = score_group_len_legacy(i)
      for j in range(0, length+1):
        ## MAC
        if not j == length:
          stride = 16
          for k in range(stride):
            if (j*stride+k) >= len(cmd_score_mac[i]):
              break
            emit_cmds(cmd_score_mac[i][j*stride+k], "score")
        ## MVSB
        if not j == 0:
          if (j - 1) < len(cmd_score_mvsb[i]):
            emit_cmds(cmd_score_mvsb[i][j-1], "score")
        ## BARRIER
        if not j == length:
          emit_barrier()

      # SoftMax
      ## SFM (Head0)
      emit_cmds(cmd_sfm[i], "softmax")
      ## MVGB (Head0)
      emit_cmds(cmd_context_mvgb[i], "context")
      ## BARRIER
      emit_barrier()

      # Context
      length = len(cmd_context_mac[i])
      for j in range(0, length+1):
        ## MAC
        if not j == length:
          if j < len(cmd_context_mac[i]):
            emit_cmds(cmd_context_mac[i][j], "context")
        ## MVSB
        if not j == 0:
          if (j - 1) < len(cmd_context_mvsb[i]):
            emit_cmds(cmd_context_mvsb[i][j-1], "context")
        ## BARRIER
        if not j == length:
          emit_barrier()

  if len(total_cmd) != len(total_stage_tags):
    raise RuntimeError(
        f"internal stage tag length mismatch: cmds={len(total_cmd)} tags={len(total_stage_tags)}")

  with open(trace_file_name, 'w') as trace_file:
    for cmd in total_cmd:
      trace_file.write(cmd + "\n")

  stage_tag_file = trace_file_name + ".stage_tags.txt"
  with open(stage_tag_file, 'w') as tag_file:
    for stage_tag in total_stage_tags:
      tag_file.write(str(stage_tag) + "\n")

  starc_mapping_out_of_channel = sum(
      int(item.get('out_of_channel_count', 0)) for item in starc_mapping_stats)
  if starc_mode and resolved_starc_bitmap_layout == 'starc_physical':
    print(
        "STARC physical->AttAcc remap: "
        f"entries={len(starc_mapping_stats)}, "
        f"out_of_channel={starc_mapping_out_of_channel}")

  if stage_meta_out is not None:
    stage_counts = _stage_counts(bool(sparse_decode))
    trace_counts = _count_cmds(total_cmd)
    cluster_counts = stage_counts.get('sparse_cluster', _count_cmds([]))
    cluster_amortize = max(1, int(cluster_amortize_tokens))
    meta = {
        'trace_file': trace_file_name,
        'stage_tag_file': stage_tag_file,
        'stage_tag_total': len(total_stage_tags),
        'sparse_decode': bool(sparse_decode),
        'sparse_bitmap_used': bool(bitmap_2d is not None),
        'sparse_bitmap_source_mode': bitmap_source_mode,
        'sparse_bitmap_path': sparse_bitmap_path,
        'sparse_threshold_path': sparse_threshold_path,
        'sparse_threshold_z': None if threshold_meta is None else threshold_meta.get('z', None),
        'sparse_bitmap_meta': bitmap_meta,
        'sparse_select_mode_requested': sparse_select_mode,
        'sparse_select_mode_effective': effective_sparse_select_mode,
        'sparse_random_seed': int(sparse_random_seed),
        'sparse_kv_head_offset': int(sparse_kv_head_offset),
        'sparse_row_override': bool(sparse_row_override),
        'sparse_col_override': bool(sparse_col_override),
        'sparse_pbr_window': int(sparse_pbr_window),
        'oft_row_bits': int(oft_row_bits),
        'oft_col_bits': int(oft_col_bits),
        'oft_enable_bits': int(oft_enable_bits),
        'sparse_pbk_sched': str(sparse_pbk_sched),
        'is_qk_dim64': bool(is_qk_dim64),
        'starc_mode': bool(starc_mode),
        'starc_bitmap_layout': str(resolved_starc_bitmap_layout),
        'starc_mapping_out_of_channel': int(starc_mapping_out_of_channel),
        'starc_mapping_stats': starc_mapping_stats,
        'estimate_topk_scope': sparse_estimate_topk_scope,
        'stage_command_counts': stage_counts,
        'trace_command_counts': trace_counts,
        'num_itr': int(num_itr),
        'valid_channels': [int(v) for v in valid_channels],
        'chunk_tokens': int(sparse_chunk_tokens),
        'selected_chunks_param': int(sparse_selected_chunks),
        'estimate_dim': int(sparse_estimate_dim),
        'seq_len': int(L),
        'add_cluster': bool(add_cluster),
        'cluster_formula': 'Lx4',
        'cluster_width': int(cluster_width),
        'cluster_len_override': int(cluster_len_override),
        'cluster_amortize_tokens': int(cluster_amortize),
        'cluster_stage_command_counts': cluster_counts,
        'cluster_collect_policy': 'kv_group',
        'cluster_collect_indices': [int(i) for i in cluster_collect_indices],
        'cluster_collect_count': int(len(cluster_collect_indices)),
    }
    with open(stage_meta_out, 'w') as f:
      json.dump(meta, f, indent=2)


def main():
  global dhead, max_L, data_size, n_mac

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
  parser.add_argument("-o", "--output", type=str, default="attacc_bank.trace", 
                      help="output path")
  parser.add_argument("--sparse_decode", type=int, default=0, choices=[0, 1],
                      help="Enable dynamic sparse decode trace path")
  parser.add_argument("--sparse_chunk_tokens", type=int, default=16,
                      help="Sparse decode chunk granularity in tokens")
  parser.add_argument("--sparse_selected_chunks", type=int, default=1,
                      help="Sparse decode selected chunk count per head")
  parser.add_argument("--sparse_estimate_dim", type=int, default=64,
                      help="Sparse decode estimate stage dimension")
  parser.add_argument("--sparse_bitmap_path", type=str, default=None,
                      help="NPZ path with precomputed bitmap [H,S] or token_scores [H,S]")
  parser.add_argument("--sparse_threshold_path", type=str, default=None,
                      help="Optional threshold JSON path (required only for token_scores-based bitmap mode)")
  parser.add_argument("--sparse_ratio", type=float, default=None,
                      help="Sparse ratio used to validate threshold JSON")
  parser.add_argument("--sparse_select_mode",
                      type=str,
                      default="random",
                      choices=["bitmap", "random"],
                      help="Sparse selection source: bitmap(npz) or random")
  parser.add_argument("--sparse_random_seed",
                      type=int,
                      default=0,
                      help="Random seed used when sparse_select_mode=random")
  parser.add_argument("--sparse_kv_head_offset",
                      type=int,
                      default=0,
                      help="Global KV head offset used for bitmap row selection")
  parser.add_argument("--sparse_estimate_topk_scope",
                      type=str,
                      default="kv_group",
                      choices=["kv_group", "qhead"],
                      help="Scope of estimate/topk stage in sparse decode")
  parser.add_argument("--sparse_row_override",
                      type=int,
                      default=0,
                      choices=[0, 1],
                      help="Enable row override for sparse PBK mode")
  parser.add_argument("--sparse_col_override",
                      type=int,
                      default=0,
                      choices=[0, 1],
                      help="Enable col override for sparse PBK mode")
  parser.add_argument("--sparse_pbr_window",
                      type=int,
                      default=8,
                      help="PBR row window size used by row override scheduler")
  parser.add_argument("--oft_row_bits",
                      type=int,
                      default=3,
                      help="OFT row-offset field width for write-volume modeling")
  parser.add_argument("--oft_col_bits",
                      type=int,
                      default=3,
                      help="OFT column-offset field width for write-volume modeling")
  parser.add_argument("--oft_enable_bits",
                      type=int,
                      default=1,
                      help="OFT enable field width for write-volume modeling")
  parser.add_argument("--sparse_pbk_sched",
                      type=str,
                      default="phase",
                      choices=["auto", "phase", "greedy"],
                      help="PBK slot scheduler mode (default: phase)")
  parser.add_argument("--is_qk_dim64",
                      type=int,
                      default=0,
                      choices=[0, 1],
                      help="Enable dim64-specific sparse score/PBK path")
  parser.add_argument("--starc_mode",
                      type=int,
                      default=0,
                      choices=[0, 1],
                      help="Enable STARC sparse scheduling branch")
  parser.add_argument("--starc_bitmap_layout",
                      type=str,
                      default="auto",
                      choices=["auto", "attacc", "starc_physical"],
                      help="Interpretation of STARC bitmap indices before trace scheduling")
  parser.add_argument("--add_cluster",
                      type=int,
                      default=0,
                      choices=[0, 1],
                      help="Enable STARC-like clustering overhead stage")
  parser.add_argument("--cluster_width",
                      type=int,
                      default=16,
                      help="Cluster width used by clustering overhead model")
  parser.add_argument("--cluster_len_override",
                      type=int,
                      default=0,
                      help="Override clustering length; 0 uses runtime sequence length")
  parser.add_argument("--cluster_amortize_tokens",
                      type=int,
                      default=1,
                      help="Amortization denominator for reporting cluster overhead")
  parser.add_argument("--stage_meta_out", type=str, default=None,
                      help="Optional output JSON path for stage-level command metadata")

  args = parser.parse_args()

  dhead = args.dhead
  max_L = args.maxlen
  L = args.seqlen
  num_kv_heads = args.num_kv_heads
  gqa_group_size = args.gqa_group_size
  window_size = args.window_size

  data_size = args.dbyte
  n_mac = int(HBM_GS['col'] / data_size)

  print("------   Make a trace of bank-level AttAcc   ------")

  args_dict = vars(args)
  print("All Arguments:")
  for key, value in args_dict.items():
      print(f"     {key}: {value}")
  print("---------------------------------------------------")
  if args.sparse_row_override and not args.sparse_col_override:
    raise ValueError(
        "sparse_row_override=1 with sparse_col_override=0 is not supported")
  if args.starc_mode:
    if args.sparse_row_override or args.sparse_col_override or args.is_qk_dim64:
      raise ValueError(
          "--starc_mode requires --sparse_row_override=0, "
          "--sparse_col_override=0, and --is_qk_dim64=0")
  run_attention(dhead,
                num_kv_heads,
                gqa_group_size,
                L,
                window_size,
                args.output,
                sparse_decode=bool(args.sparse_decode),
                sparse_chunk_tokens=args.sparse_chunk_tokens,
                sparse_selected_chunks=args.sparse_selected_chunks,
                sparse_estimate_dim=args.sparse_estimate_dim,
                sparse_bitmap_path=args.sparse_bitmap_path,
                sparse_threshold_path=args.sparse_threshold_path,
                sparse_ratio=args.sparse_ratio,
                sparse_select_mode=args.sparse_select_mode,
                sparse_random_seed=args.sparse_random_seed,
                sparse_kv_head_offset=args.sparse_kv_head_offset,
                sparse_estimate_topk_scope=args.sparse_estimate_topk_scope,
                sparse_row_override=bool(args.sparse_row_override),
                sparse_col_override=bool(args.sparse_col_override),
                sparse_pbr_window=args.sparse_pbr_window,
                oft_row_bits=args.oft_row_bits,
                oft_col_bits=args.oft_col_bits,
                oft_enable_bits=args.oft_enable_bits,
                sparse_pbk_sched=args.sparse_pbk_sched,
                is_qk_dim64=bool(args.is_qk_dim64),
                starc_mode=bool(args.starc_mode),
                starc_bitmap_layout=args.starc_bitmap_layout,
                add_cluster=bool(args.add_cluster),
                cluster_width=args.cluster_width,
                cluster_len_override=args.cluster_len_override,
                cluster_amortize_tokens=args.cluster_amortize_tokens,
                stage_meta_out=args.stage_meta_out)


if __name__ == "__main__":
  main()
