#include "models.h"

void llama_model_deberta_v2::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS, hparams.f_norm_eps);
    ml.get_key(LLM_KV_ATTENTION_RELATIVE_BUCKETS_COUNT, hparams.n_rel_attn_bkts);

    switch (hparams.n_layer()) {
        case 12:
            type = LLM_TYPE_109M; break;
        case 24:
            type = LLM_TYPE_335M; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_deberta_v2::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    tok_embd  = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,  "weight"), {n_embd, n_vocab}, 0);
    type_embd = create_tensor(tn(LLM_TENSOR_TOKEN_TYPES, "weight"), {n_embd, n_token_types}, TENSOR_NOT_REQUIRED);

    tok_norm   = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD_NORM, "weight", 0), {n_embd}, 0);
    tok_norm_b = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD_NORM, "bias",   0), {n_embd}, 0);

    rel_embd        = create_tensor(tn(LLM_TENSOR_REL_EMBD,      "weight"), {n_embd, hparams.n_rel_attn_bkts}, 0);
    rel_embd_norm   = create_tensor(tn(LLM_TENSOR_REL_EMBD_NORM, "weight"), {n_embd}, TENSOR_NOT_REQUIRED);
    rel_embd_norm_b = create_tensor(tn(LLM_TENSOR_REL_EMBD_NORM, "bias"),   {n_embd}, TENSOR_NOT_REQUIRED);

    cls   = create_tensor(tn(LLM_TENSOR_CLS, "weight"), {n_embd, n_embd}, TENSOR_NOT_REQUIRED);
    cls_b = create_tensor(tn(LLM_TENSOR_CLS, "bias"),   {n_embd},         TENSOR_NOT_REQUIRED);

    cls_out   = create_tensor(tn(LLM_TENSOR_CLS_OUT, "weight"), {n_embd, hparams.n_cls_out}, TENSOR_NOT_REQUIRED);
    cls_out_b = create_tensor(tn(LLM_TENSOR_CLS_OUT, "bias"),   {hparams.n_cls_out},         TENSOR_NOT_REQUIRED);

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.wq   = create_tensor(tn(LLM_TENSOR_ATTN_Q, "weight", i), {n_embd, n_embd_gqa}, 0);
        layer.wq_b = create_tensor(tn(LLM_TENSOR_ATTN_Q, "bias",   i), {n_embd_gqa}, TENSOR_NOT_REQUIRED);
        layer.wk   = create_tensor(tn(LLM_TENSOR_ATTN_K, "weight", i), {n_embd, n_embd_gqa}, 0);
        layer.wk_b = create_tensor(tn(LLM_TENSOR_ATTN_K, "bias",   i), {n_embd_gqa}, TENSOR_NOT_REQUIRED);
        layer.wv   = create_tensor(tn(LLM_TENSOR_ATTN_V, "weight", i), {n_embd, n_embd_gqa}, 0);
        layer.wv_b = create_tensor(tn(LLM_TENSOR_ATTN_V, "bias",   i), {n_embd_gqa}, TENSOR_NOT_REQUIRED);

        layer.wo   = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd, n_embd}, 0);
        layer.wo_b = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "bias",   i), {n_embd}, TENSOR_NOT_REQUIRED);

        layer.attn_out_norm   = create_tensor(tn(LLM_TENSOR_ATTN_OUT_NORM, "weight", i), {n_embd}, 0);
        layer.attn_out_norm_b = create_tensor(tn(LLM_TENSOR_ATTN_OUT_NORM, "bias",   i), {n_embd}, 0);

        layer.ffn_up     = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, n_ff}, 0);
        layer.ffn_up_b   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "bias",   i), {n_ff}, TENSOR_NOT_REQUIRED);
        layer.ffn_down   = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {n_ff, n_embd}, 0);
        layer.ffn_down_b = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "bias",   i), {n_embd}, TENSOR_NOT_REQUIRED);

        layer.layer_out_norm   = create_tensor(tn(LLM_TENSOR_LAYER_OUT_NORM, "weight", i), {n_embd}, 0);
        layer.layer_out_norm_b = create_tensor(tn(LLM_TENSOR_LAYER_OUT_NORM, "bias",   i), {n_embd}, 0);
    }
}

std::unique_ptr<llm_graph_context> llama_model_deberta_v2::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}

llama_model_deberta_v2::graph::graph(const llama_model & model, const llm_graph_params & params) : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    const int64_t n_bkts      = hparams.n_rel_attn_bkts;

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);

    if (model.type_embd) {
        ggml_tensor * type_row0 = ggml_view_1d(ctx0, model.type_embd, n_embd, 0);
        inpL = ggml_add(ctx0, inpL, type_row0);
    }
    cb(inpL, "inp_embd", -1);

    inpL = build_norm(inpL, model.tok_norm, model.tok_norm_b, LLM_NORM, 0);
    cb(inpL, "inp_norm", 0);

    // disentangled relative position embeddings, shared across layers
    ggml_tensor * rel = model.rel_embd; // {n_embd, n_bkts}
    if (model.rel_embd_norm) {
        rel = ggml_cast(ctx0, rel, GGML_TYPE_F32);
        rel = build_norm(rel, model.rel_embd_norm, model.rel_embd_norm_b, LLM_NORM, -1);
    }

    const float span = (float) (n_bkts / 2); // att_span = position_buckets

    // relative position matrix relpos[key, query] = query - key
    ggml_tensor * ar = ggml_arange(ctx0, 0.0f, (float) n_tokens, 1.0f);
    ggml_tensor * qb = ggml_repeat_4d(ctx0, ggml_reshape_2d(ctx0, ar, 1, n_tokens), n_tokens, n_tokens, 1, 1);
    ggml_tensor * kb = ggml_repeat_4d(ctx0, ggml_reshape_2d(ctx0, ar, n_tokens, 1), n_tokens, n_tokens, 1, 1);
    ggml_tensor * relpos = ggml_sub(ctx0, qb, kb); // [key, query]

    // logarithmic bucketing (DeBERTa make_log_bucket_position): positions with
    // |relpos| <= mid stay linear, larger ones are compressed on a log scale
    {
        const float mid       = (float) (n_bkts / 4); // position_buckets / 2
        const float maxpos    = (float) hparams.n_ctx_train;
        const float log_scale = (mid - 1.0f) / logf((maxpos - 1.0f) / mid);

        ggml_tensor * absr  = ggml_abs(ctx0, relpos);
        ggml_tensor * ratio = ggml_clamp(ctx0, ggml_scale(ctx0, absr, 1.0f / mid), 1.0f, 1e30f);
        ggml_tensor * inner = ggml_scale(ctx0, ggml_log(ctx0, ratio), log_scale);
        // ceil(inner) for inner >= 0 via truncating (inner + 1 - eps)
        ggml_tensor * ceil_f = ggml_cast(ctx0, ggml_cast(ctx0, ggml_scale_bias(ctx0, inner, 1.0f, 1.0f - 1e-4f), GGML_TYPE_I32), GGML_TYPE_F32);
        ggml_tensor * logval = ggml_mul(ctx0, ggml_sgn(ctx0, relpos), ggml_scale_bias(ctx0, ceil_f, 1.0f, mid));
        ggml_tensor * mask   = ggml_step(ctx0, ggml_scale_bias(ctx0, absr, 1.0f, -mid)); // 1 if |relpos| > mid
        relpos = ggml_add(ctx0, relpos, ggml_mul(ctx0, mask, ggml_sub(ctx0, logval, relpos)));
    }

    ggml_tensor * bkt = ggml_clamp(ctx0, ggml_scale_bias(ctx0, relpos, 1.0f, span), 0.0f, (float) (n_bkts - 1));

    // content-to-position gather index: query*n_bkts + bucket
    ggml_tensor * c2p_idx = ggml_cast(ctx0, ggml_reshape_1d(ctx0, ggml_add(ctx0, bkt, ggml_scale(ctx0, qb, (float) n_bkts)), n_tokens * n_tokens), GGML_TYPE_I32);
    // position-to-content gather index: key*n_bkts + bucket
    ggml_tensor * p2c_idx = ggml_cast(ctx0, ggml_reshape_1d(ctx0, ggml_add(ctx0, bkt, ggml_scale(ctx0, kb, (float) n_bkts)), n_tokens * n_tokens), GGML_TYPE_I32);

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    for (int il = 0; il < n_layer; ++il) {
        cur = inpL;

        // content projections
        ggml_tensor * Qcur = ggml_add(ctx0, ggml_mul_mat(ctx0, model.layers[il].wq, cur), model.layers[il].wq_b);
        ggml_tensor * Kcur = ggml_add(ctx0, ggml_mul_mat(ctx0, model.layers[il].wk, cur), model.layers[il].wk_b);
        ggml_tensor * Vcur = ggml_add(ctx0, ggml_mul_mat(ctx0, model.layers[il].wv, cur), model.layers[il].wv_b);

        Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head, n_tokens);
        Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head, n_tokens);
        Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head, n_tokens);

        // [n_embd_head, n_tokens, n_head]
        ggml_tensor * q = ggml_permute(ctx0, Qcur, 0, 2, 1, 3);
        ggml_tensor * k = ggml_permute(ctx0, Kcur, 0, 2, 1, 3);
        ggml_tensor * v = ggml_cont(ctx0, ggml_permute(ctx0, Vcur, 1, 2, 0, 3));

        // content-to-content
        ggml_tensor * kq = ggml_mul_mat(ctx0, k, q); // [key, query, n_head]

        const float scale = 1.0f / sqrtf(3.0f * float(n_embd_head));

        {
            // position projections (share_att_key: reuse wq/wk)
            ggml_tensor * pos_k = ggml_mul_mat(ctx0, model.layers[il].wk, rel);
            ggml_tensor * pos_q = ggml_mul_mat(ctx0, model.layers[il].wq, rel);
            if (model.layers[il].wk_b) {
                pos_k = ggml_add(ctx0, pos_k, model.layers[il].wk_b);
            }
            if (model.layers[il].wq_b) {
                pos_q = ggml_add(ctx0, pos_q, model.layers[il].wq_b);
            }
            pos_k = ggml_reshape_3d(ctx0, pos_k, n_embd_head, n_head, n_bkts);
            pos_q = ggml_reshape_3d(ctx0, pos_q, n_embd_head, n_head, n_bkts);
            ggml_tensor * pk = ggml_permute(ctx0, pos_k, 0, 2, 1, 3); // [d, n_bkts, h]
            ggml_tensor * pq = ggml_permute(ctx0, pos_q, 0, 2, 1, 3);

            // content-to-position: Q . pos_k^T -> [n_bkts, query, h] -> [h, n_bkts, query]
            ggml_tensor * c2p = ggml_mul_mat(ctx0, pk, q);              // [n_bkts, query, h]
            c2p = ggml_cont(ctx0, ggml_permute(ctx0, c2p, 1, 2, 0, 3)); // [h, n_bkts, query]
            c2p = ggml_reshape_2d(ctx0, c2p, n_head, n_bkts * n_tokens);
            c2p = ggml_get_rows(ctx0, c2p, c2p_idx);                    // [h, key*query]
            c2p = ggml_reshape_3d(ctx0, c2p, n_head, n_tokens, n_tokens); // [h, key, query]
            ggml_tensor * c2p_bias = ggml_cont(ctx0, ggml_permute(ctx0, c2p, 2, 0, 1, 3)); // [key, query, h]

            // position-to-content: K . pos_q^T -> [n_bkts, key, h] -> [h, n_bkts, key]
            ggml_tensor * p2c = ggml_mul_mat(ctx0, pq, k);             // [n_bkts, key, h]
            p2c = ggml_cont(ctx0, ggml_permute(ctx0, p2c, 1, 2, 0, 3)); // [h, n_bkts, key]
            p2c = ggml_reshape_2d(ctx0, p2c, n_head, n_bkts * n_tokens);
            p2c = ggml_get_rows(ctx0, p2c, p2c_idx);                    // [h, key*query]
            p2c = ggml_reshape_3d(ctx0, p2c, n_head, n_tokens, n_tokens); // [h, key, query]
            ggml_tensor * p2c_bias = ggml_cont(ctx0, ggml_permute(ctx0, p2c, 2, 0, 1, 3)); // [key, query, h]

            kq = ggml_add(ctx0, kq, c2p_bias);
            kq = ggml_add(ctx0, kq, p2c_bias);
        }

        kq = ggml_soft_max_ext(ctx0, kq, nullptr, scale, 0.0f);

        ggml_tensor * kqv = ggml_mul_mat(ctx0, v, kq); // [d, query, h]
        kqv = ggml_permute(ctx0, kqv, 0, 2, 1, 3);
        cur = ggml_cont_2d(ctx0, kqv, n_embd, n_tokens);

        cur = ggml_add(ctx0, ggml_mul_mat(ctx0, model.layers[il].wo, cur), model.layers[il].wo_b);

        if (il == n_layer - 1 && inp_out_ids) {
            cur  = ggml_get_rows(ctx0, cur, inp_out_ids);
            inpL = ggml_get_rows(ctx0, inpL, inp_out_ids);
        }

        cur = ggml_add(ctx0, cur, inpL);
        cur = build_norm(cur, model.layers[il].attn_out_norm, model.layers[il].attn_out_norm_b, LLM_NORM, il);

        ggml_tensor * ffn_inp = cur;

        cur = build_ffn(cur,
                model.layers[il].ffn_up, model.layers[il].ffn_up_b, NULL,
                NULL, NULL, NULL,
                model.layers[il].ffn_down, model.layers[il].ffn_down_b, NULL, NULL,
                LLM_FFN_GELU_ERF, LLM_FFN_SEQ, il);

        cur = ggml_add(ctx0, cur, ffn_inp);
        cur = build_norm(cur, model.layers[il].layer_out_norm, model.layers[il].layer_out_norm_b, LLM_NORM, il);

        inpL = cur;
    }

    cur = inpL;
    cb(cur, "result_embd", -1);
    res->t_embd = cur;

    ggml_build_forward_expand(gf, cur);
}
