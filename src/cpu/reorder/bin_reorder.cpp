/*******************************************************************************
* Copyright 2021 Intel Corporation
*
* Licensed under the Apache License, Version 2.0 (the "License");
* you may not use this file except in compliance with the License.
* You may obtain a copy of the License at
*
*     http://www.apache.org/licenses/LICENSE-2.0
*
* Unless required by applicable law or agreed to in writing, software
* distributed under the License is distributed on an "AS IS" BASIS,
* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
* See the License for the specific language governing permissions and
* limitations under the License.
*******************************************************************************/

#include "cpu/reorder/bin_reorder.hpp"

#include <algorithm>
#include <cstring>

#include "common/dnnl_thread.hpp"
#include "common/type_helpers.hpp"

namespace dnnl {
namespace impl {
namespace cpu {

DEFINE_PD_CREATE(bin_reorder_t::pd_t)

status_t bin_reorder_t::pd_t::init(const engine_t *engine,
        const engine_t *src_engine, const engine_t *dst_engine) {
    using namespace data_type;
    using namespace format_tag;

    VDISPATCH_REORDER(impl::is_dense_format_kind({src_md(), dst_md()}),
            VERBOSE_UNSUPPORTED_SPARSE_CFG);

    const memory_desc_wrapper input_d(src_md());
    const memory_desc_wrapper output_d(dst_md());

    VDISPATCH_REORDER(
            utils::one_of(bin, input_d.data_type(), output_d.data_type()),
            VERBOSE_UNSUPPORTED_DT);
    VDISPATCH_REORDER(attr()->has_default_values(), VERBOSE_UNSUPPORTED_ATTR);
    VDISPATCH_REORDER(input_d.ndims() == 4 && output_d.ndims() == 4,
            VERBOSE_UNSUPPORTED_TAG);

    if (input_d.data_type() == bin && output_d.data_type() == bin) {
        if (input_d == output_d && input_d.is_dense(true)
                && output_d.is_dense(true)) {
            kind_ = kind_t::direct_copy;
            return status::success;
        }
        const auto dst_tag = output_d.matches_one_of_tag(OIhw8o32i, OIhw16o32i);
        if (dst_tag != format_tag::undef) {
            kind_ = kind_t::bin_to_oihw_blk;
            dst_tag_ = dst_tag;
            return status::success;
        }
    } else if (input_d.data_type() == f32 && output_d.data_type() == bin) {
        if (input_d.matches_one_of_tag(nchw, nhwc) != format_tag::undef
                && output_d.matches_tag(nhwc)) {
            kind_ = kind_t::f32_to_bin_nhwc;
            return status::success;
        }
    }

    return status::unimplemented;
}

status_t bin_reorder_t::execute(const exec_ctx_t &ctx) const {
    const auto input_d = ctx.memory_mdw(DNNL_ARG_FROM, pd()->src_md());
    const auto output_d = ctx.memory_mdw(DNNL_ARG_TO, pd()->dst_md());

    switch (pd()->kind_) {
        case kind_t::direct_copy: {
            const auto *input = CTX_IN_MEM(const uint8_t *, DNNL_ARG_FROM);
            auto *output = CTX_OUT_MEM(uint8_t *, DNNL_ARG_TO);
            const size_t sz = input_d.size();
            if (sz > 0) std::memcpy(output, input, sz);
            return status::success;
        }
        case kind_t::f32_to_bin_nhwc: {
            const auto *input = CTX_IN_MEM(const float *, DNNL_ARG_FROM);
            auto *output = CTX_OUT_MEM(uint8_t *, DNNL_ARG_TO);

            const auto &dims = input_d.dims();
            const int C = static_cast<int>(dims[1]);
            const int H = static_cast<int>(dims[2]);
            const int W = static_cast<int>(dims[3]);

            constexpr int nbits = 8;
            const int CB = utils::div_up(C, nbits);

            auto ker = [&](const float *i, uint8_t *o) {
                for (int cb = 0; cb < CB; ++cb) {
                    uint8_t bin_val = 0x00;
                    for (int c = cb * nbits, shift = 0;
                            c < std::min(C, (cb + 1) * nbits); c++, shift++) {
                        const ptrdiff_t flat_off
                                = c * input_d.blocking_desc().strides[1];
                        const auto bit = static_cast<uint8_t>(
                                (i[flat_off] > 0) ? 0x01 : 0x00);
                        bin_val |= (bit << shift);
                    }
                    o[cb] = bin_val;
                }
            };

            parallel_nd(dims[0], H, W, [&](dim_t n, int h, int w) {
                const auto iidx = input_d.blk_off(n, 0, h, w);
                const auto oidx = output_d.blk_off(n, 0, h, w);
                ker(&input[iidx], &output[oidx / nbits]);
            });
            return status::success;
        }
        case kind_t::bin_to_oihw_blk: {
            const auto *input = CTX_IN_MEM(const uint8_t *, DNNL_ARG_FROM);
            auto *output = CTX_OUT_MEM(uint8_t *, DNNL_ARG_TO);

            const int blksize_o
                    = pd()->dst_tag_ == format_tag::OIhw8o32i ? 8 : 16;
            constexpr int blksize_i = 32;

            const auto &dims = input_d.dims();
            const auto &pdims = output_d.padded_dims();

            const int OC = static_cast<int>(dims[0]);
            const int NB_OC = static_cast<int>(pdims[0]) / blksize_o;
            const int IC = static_cast<int>(dims[1]);
            const int NB_IC = static_cast<int>(pdims[1]) / blksize_i;
            const int H = static_cast<int>(dims[2]);
            const int W = static_cast<int>(dims[3]);

            constexpr int nbits = 8;

            auto extract_bit = [](uint8_t val, uint8_t bit) -> uint8_t {
                return static_cast<uint8_t>((val >> bit) & 0x0001);
            };

            parallel_nd(NB_OC, NB_IC, H, W,
                    [&](int nb_oc, int nb_ic, int h, int w) {
                const int oc_block
                        = nstl::min(blksize_o, OC - nb_oc * blksize_o);
                const int ic_block
                        = nstl::min(blksize_i, IC - nb_ic * blksize_i);

                for (int oc = 0; oc < oc_block; ++oc) {
                    for (int icb = 0; icb < utils::div_up(ic_block, nbits);
                            ++icb) {
                        uint8_t bin_val = 0x00;
                        for (int ic = icb * nbits, shift = 0;
                                ic < std::min(IC, (icb + 1) * nbits);
                                ic++, shift++) {
                            const size_t iidx = (blksize_o * nb_oc + oc)
                                            * input_d.blocking_desc().strides[0]
                                    + (blksize_i * nb_ic + ic)
                                            * input_d.blocking_desc().strides[1]
                                    + h * input_d.blocking_desc().strides[2]
                                    + w;

                            const uint8_t bit = extract_bit(input[iidx / nbits],
                                    static_cast<uint8_t>(iidx % nbits));
                            bin_val |= (bit << shift);
                        }

                        const size_t oidx = output_d.blk_off(nb_oc, nb_ic, h, w)
                                + oc * blksize_i + icb * nbits;
                        output[oidx / nbits] = bin_val;
                    }
                }
            });
            return status::success;
        }
        default: return status::unimplemented;
    }
}

} // namespace cpu
} // namespace impl
} // namespace dnnl
