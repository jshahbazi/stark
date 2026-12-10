// SPDX-License-Identifier: Apache-2.0
// Synthetic cache/recurrent snapshot lifecycle checks; no model is loaded.
use super::*;

fn bytes(len: usize, value: u8) -> Vec<u8> {
    vec![value; len]
}

fn synthetic_state(ctx: &MetalContext) -> Result<DecodeState> {
    let recurrent = Tensor::from_f32(ctx, &[1.0, 2.0], &[2])?;
    let conv = |value| Tensor::from_bytes(ctx, &bytes(4, value), &[2], DType::BF16);
    let k_cache = KvCache::zeros(ctx, KvFormat::Bf16, 1, 16, 4)?;
    let v_cache = KvCache::zeros(ctx, KvFormat::Bf16, 1, 16, 4)?;
    k_cache.values.write_bytes(&bytes(k_cache.values.byte_len(), 0x31))?;
    v_cache.values.write_bytes(&bytes(v_cache.values.byte_len(), 0x42))?;
    let idx_keys = Tensor::from_bytes(
        ctx,
        &bytes(16 * INDEXER_D * 2, 0x53),
        &[16, INDEXER_D],
        DType::BF16,
    )?;
    let blk_keys = Tensor::from_bytes(
        ctx,
        &bytes(4 * INDEXER_D * 2, 0x64),
        &[4, INDEXER_D],
        DType::BF16,
    )?;
    Ok(DecodeState {
        owner: std::sync::Weak::new(),
        pos: 5,
        rope_delta: 0,
        capacity: 16,
        layers: vec![
            LayerState::Gdn {
                state: recurrent,
                layout: GdnStateLayout::KeyValue,
                conv_windows: [conv(0x75)?, conv(0x86)?],
            },
            LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys },
        ],
        conv_slot: 0,
        ple: None,
        mtp: None,
        spec: None,
        kv_format: KvFormat::Bf16,
        kv_heads: 1,
        head_dim: 4,
        ratio: 4,
    })
}

#[test]
fn attention_tail_restores_only_touched_qsa_rows_from_partial_block() -> Result<()> {
    let ctx = MetalContext::new()?;
    let state = synthetic_state(&ctx)?;
    let tail = LoopAttentionTail::capture(&ctx, &state, 1..2, state.pos, 3, 4)?;
    let LayerState::Attn { k_cache, v_cache, idx_keys, blk_keys } = &state.layers[1]
    else {
        unreachable!("synthetic attention layer")
    };
    let expected_k = k_cache.values.raw_bytes().to_vec();
    let expected_v = v_cache.values.raw_bytes().to_vec();
    let expected_idx = idx_keys.raw_bytes().to_vec();
    let expected_blk = blk_keys.raw_bytes().to_vec();

    // The replay overwrites the current K/V and indexer interval and the
    // completed block row. It leaves the old prefix and unrelated rows alone.
    let k_tail = k_cache.values.view(5 * 4, &[3 * 4])?;
    let v_tail = v_cache.values.view(5 * 4, &[3 * 4])?;
    let idx_tail = idx_keys.view(5 * INDEXER_D, &[3 * INDEXER_D])?;
    let block_tail = blk_keys.view(INDEXER_D, &[INDEXER_D])?;
    for view in [&k_tail, &v_tail, &idx_tail, &block_tail] {
        view.write_bytes(&bytes(view.byte_len(), 0xee))?;
    }
    let outside_k = k_cache.values.raw_bytes()[..5 * 4 * 2].to_vec();
    let outside_idx = idx_keys.raw_bytes()[..5 * INDEXER_D * 2].to_vec();
    let outside_block0 = blk_keys.raw_bytes()[..INDEXER_D * 2].to_vec();
    tail.restore(&ctx)?;

    ensure!(
        k_cache.values.raw_bytes()[5 * 4 * 2..8 * 4 * 2]
            == expected_k[5 * 4 * 2..8 * 4 * 2]
            && v_cache.values.raw_bytes()[5 * 4 * 2..8 * 4 * 2]
                == expected_v[5 * 4 * 2..8 * 4 * 2],
        "attention replay did not restore P1 K/V tail"
    );
    ensure!(
        idx_keys.raw_bytes()[5 * INDEXER_D * 2..8 * INDEXER_D * 2]
            == expected_idx[5 * INDEXER_D * 2..8 * INDEXER_D * 2]
            && blk_keys.raw_bytes()[INDEXER_D * 2..2 * INDEXER_D * 2]
                == expected_blk[INDEXER_D * 2..2 * INDEXER_D * 2],
        "attention replay did not restore P1 indexer tail and completed block"
    );
    ensure!(
        k_cache.values.raw_bytes()[..5 * 4 * 2] == outside_k
            && idx_keys.raw_bytes()[..5 * INDEXER_D * 2] == outside_idx
            && blk_keys.raw_bytes()[..INDEXER_D * 2] == outside_block0
            && blk_keys.raw_bytes()[2 * INDEXER_D * 2..]
                == expected_blk[2 * INDEXER_D * 2..],
        "attention tail restore changed cache rows outside the captured tail"
    );
    Ok(())
}

#[test]
fn recurrent_snapshots_restore_pre_and_p1_windows_in_the_selected_slot() -> Result<()> {
    let ctx = MetalContext::new()?;
    let mut state = synthetic_state(&ctx)?;
    let pre = LoopRecurrentSnapshot::capture(&ctx, &state, 0..1, 0)?;
    let pre_state = match &state.layers[0] {
        LayerState::Gdn { state, .. } => state.raw_bytes().to_vec(),
        LayerState::Attn { .. } => unreachable!(),
    };
    let pre_window = match &state.layers[0] {
        LayerState::Gdn { conv_windows, .. } => conv_windows[0].raw_bytes().to_vec(),
        LayerState::Attn { .. } => unreachable!(),
    };

    let LayerState::Gdn { state: recurrent, conv_windows, .. } = &state.layers[0]
    else {
        unreachable!("synthetic recurrent layer")
    };
    let recurrent = recurrent.clone();
    let conv_windows = conv_windows.clone();
    recurrent.write_bytes(bytemuck::cast_slice(&[3.0f32, 4.0]))?;
    conv_windows[1].write_bytes(&bytes(conv_windows[1].byte_len(), 0x97))?;
    let p1 = LoopRecurrentSnapshot::capture(&ctx, &state, 0..1, 1)?;
    let p1_state = recurrent.raw_bytes().to_vec();
    let p1_window = conv_windows[1].raw_bytes().to_vec();

    recurrent.write_bytes(bytemuck::cast_slice(&[5.0f32, 6.0]))?;
    conv_windows[1].write_bytes(&bytes(conv_windows[1].byte_len(), 0xa8))?;
    pre.restore(&ctx, &mut state)?;
    ensure!(
        recurrent.raw_bytes() == pre_state && conv_windows[0].raw_bytes() == pre_window,
        "pre-P1 restore missed its recurrent state or source window"
    );

    recurrent.write_bytes(bytemuck::cast_slice(&[7.0f32, 8.0]))?;
    conv_windows[1].write_bytes(&bytes(conv_windows[1].byte_len(), 0xb9))?;
    p1.restore(&ctx, &mut state)?;
    ensure!(
        recurrent.raw_bytes() == p1_state && conv_windows[1].raw_bytes() == p1_window,
        "P1 restore missed the post-P1 recurrent state or destination window"
    );
    ensure!(state.conv_slot == 0, "loop snapshots changed the active conv slot");
    Ok(())
}
