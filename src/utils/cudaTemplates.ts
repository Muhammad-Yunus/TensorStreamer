export const DEFAULT_CUSTOM_CU_TEMPLATE = `extern "C" __global__
void custom_cuda_kernel(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ dst,
    int width,
    int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < width && y < height) {
        int idx = (y * width + x) * 3;
        dst[idx + 0] = src[idx + 0];
        dst[idx + 1] = src[idx + 1];
        dst[idx + 2] = src[idx + 2];
    }
}`;

export const CUDA_TEMPLATE_KERNELS: Record<string, string> = {
  'lib-cuda-cvt': `extern "C" __global__
void tv_nv12_to_rgb(
    const unsigned char* __restrict__ y_plane,
    const unsigned char* __restrict__ uv_plane,
    unsigned char* __restrict__ rgb_out,
    int width,
    int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    int y_val = (int)y_plane[y * width + x];
    int uv_idx = (y >> 1) * width + (x & ~1);
    int u_val = (int)uv_plane[uv_idx] - 128;
    int v_val = (int)uv_plane[uv_idx + 1] - 128;
    int c = y_val - 16;
    int r = (298 * c + 409 * v_val + 128) >> 8;
    int g = (298 * c - 100 * u_val - 208 * v_val + 128) >> 8;
    int b = (298 * c + 516 * u_val + 128) >> 8;
    int out_idx = (y * width + x) * 3;
    rgb_out[out_idx + 0] = (unsigned char)(r < 0 ? 0 : (r > 255 ? 255 : r));
    rgb_out[out_idx + 1] = (unsigned char)(g < 0 ? 0 : (g > 255 ? 255 : g));
    rgb_out[out_idx + 2] = (unsigned char)(b < 0 ? 0 : (b > 255 ? 255 : b));
}`,

  'lib-cuda-bilateral': `extern "C" __global__
void tv_bilateral_filter(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ dst,
    int width,
    int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    int center_idx = (y * width + x) * 3;
    float c0 = (float)src[center_idx + 0];
    float c1 = (float)src[center_idx + 1];
    float c2 = (float)src[center_idx + 2];
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, wsum = 0.0f;
    const float inv_2s2 = -1.0f / (2.0f * 4.0f * 4.0f);
    const float inv_2r2 = -1.0f / (2.0f * 35.0f * 35.0f);
    for (int dy = -2; dy <= 2; ++dy) {
        int ny = y + dy;
        ny = ny < 0 ? 0 : (ny >= height ? height - 1 : ny);
        for (int dx = -2; dx <= 2; ++dx) {
            int nx = x + dx;
            nx = nx < 0 ? 0 : (nx >= width ? width - 1 : nx);
            int nidx = (ny * width + nx) * 3;
            float n0 = (float)src[nidx + 0];
            float n1 = (float)src[nidx + 1];
            float n2 = (float)src[nidx + 2];
            float ds2 = (float)(dx * dx + dy * dy);
            float dr2 = ((n0 - c0) * (n0 - c0) + (n1 - c1) * (n1 - c1) + (n2 - c2) * (n2 - c2)) / 3.0f;
            float w = expf(ds2 * inv_2s2 + dr2 * inv_2r2);
            sum0 += n0 * w;
            sum1 += n1 * w;
            sum2 += n2 * w;
            wsum += w;
        }
    }
    dst[center_idx + 0] = (unsigned char)fminf(255.0f, fmaxf(0.0f, sum0 / wsum));
    dst[center_idx + 1] = (unsigned char)fminf(255.0f, fmaxf(0.0f, sum1 / wsum));
    dst[center_idx + 2] = (unsigned char)fminf(255.0f, fmaxf(0.0f, sum2 / wsum));
}`,

  'lib-cuda-canny': `extern "C" __global__
void tv_sobel_canny_edge(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ dst,
    int width,
    int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    int out_idx = (y * width + x) * 3;
    if (x == 0 || y == 0 || x >= width - 1 || y >= height - 1) {
        dst[out_idx] = dst[out_idx + 1] = dst[out_idx + 2] = 0;
        return;
    }
    float lum[9];
    int k = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int p = ((y + dy) * width + (x + dx)) * 3;
            lum[k++] = 0.299f * src[p] + 0.587f * src[p + 1] + 0.114f * src[p + 2];
        }
    }
    float gx = -lum[0] + lum[2] - 2.0f * lum[3] + 2.0f * lum[5] - lum[6] + lum[8];
    float gy = -lum[0] - 2.0f * lum[1] - lum[2] + lum[6] + 2.0f * lum[7] + lum[8];
    float mag = sqrtf(gx * gx + gy * gy);
    unsigned char edge = mag > 75.0f ? (unsigned char)fminf(255.0f, mag) : (unsigned char)(mag > 32.0f ? 90 : 0);
    dst[out_idx + 0] = edge;
    dst[out_idx + 1] = edge;
    dst[out_idx + 2] = edge;
}`,

  'lib-cuda-warp': `extern "C" __global__
void tv_perspective_warp(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ dst,
    int width,
    int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    float nx = ((float)x / (float)width) * 2.0f - 1.0f;
    float ny = ((float)y / (float)height) * 2.0f - 1.0f;
    float r2 = nx * nx + ny * ny;
    float scale = 1.0f + 0.14f * r2;
    float sx = ((nx * scale + 1.0f) * 0.5f) * (float)(width - 1);
    float sy = ((ny * scale + 1.0f) * 0.5f) * (float)(height - 1);
    int out_idx = (y * width + x) * 3;
    if (sx < 0.0f || sy < 0.0f || sx >= (float)(width - 1) || sy >= (float)(height - 1)) {
        dst[out_idx] = dst[out_idx + 1] = dst[out_idx + 2] = 0;
        return;
    }
    int x0 = (int)floorf(sx), y0 = (int)floorf(sy);
    float fx = sx - x0, fy = sy - y0;
    for (int c = 0; c < 3; ++c) {
        float v00 = (float)src[(y0 * width + x0) * 3 + c];
        float v10 = (float)src[(y0 * width + x0 + 1) * 3 + c];
        float v01 = (float)src[((y0 + 1) * width + x0) * 3 + c];
        float v11 = (float)src[((y0 + 1) * width + x0 + 1) * 3 + c];
        float val = (v00 * (1.0f - fx) + v10 * fx) * (1.0f - fy) + (v01 * (1.0f - fx) + v11 * fx) * fy;
        dst[out_idx + c] = (unsigned char)fminf(255.0f, fmaxf(0.0f, val));
    }
}`,

  'lib-cuda-nvof': `extern "C" __global__
void tv_optical_flow_gradient(
    const unsigned char* __restrict__ curr,
    const unsigned char* __restrict__ prev,
    unsigned char* __restrict__ flow_rgb,
    float* __restrict__ flow_uv,
    int width,
    int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    int idx = (y * width + x) * 3;
    int xl = x > 0 ? x - 1 : 0;
    int xr = x < width - 1 ? x + 1 : width - 1;
    int yu = y > 0 ? y - 1 : 0;
    int yd = y < height - 1 ? y + 1 : height - 1;
    auto luma = [&](int px, int py, const unsigned char* buf) {
        int p = (py * width + px) * 3;
        return 0.299f * buf[p] + 0.587f * buf[p + 1] + 0.114f * buf[p + 2];
    };
    float ix = 0.5f * (luma(xr, y, curr) - luma(xl, y, curr));
    float iy = 0.5f * (luma(x, yd, curr) - luma(x, yu, curr));
    float it = luma(x, y, curr) - luma(x, y, prev);
    float denom = ix * ix + iy * iy + 64.0f;
    float u = -(ix * it) / denom;
    float v = -(iy * it) / denom;
    int uv_i = (y * width + x) * 2;
    flow_uv[uv_i + 0] = u;
    flow_uv[uv_i + 1] = v;
    float mag = fminf(255.0f, sqrtf(u * u + v * v) * 90.0f);
    flow_rgb[idx + 0] = (unsigned char)fminf(255.0f, fabsf(u) * 140.0f);
    flow_rgb[idx + 1] = (unsigned char)fminf(255.0f, mag);
    flow_rgb[idx + 2] = (unsigned char)fminf(255.0f, fabsf(v) * 140.0f);
}`,

  'lib-cuda-roi-crop': `extern "C" __global__
void tv_roi_crop_bilinear(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ dst_rgb,
    int src_w,
    int src_h,
    int dst_w,
    int dst_h,
    int roi_x,
    int roi_y,
    int roi_w,
    int roi_h
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_w || y >= dst_h) return;
    float sx = (float)roi_x + ((float)x + 0.5f) * ((float)roi_w / (float)dst_w) - 0.5f;
    float sy = (float)roi_y + ((float)y + 0.5f) * ((float)roi_h / (float)dst_h) - 0.5f;
    sx = fminf((float)(src_w - 1), fmaxf(0.0f, sx));
    sy = fminf((float)(src_h - 1), fmaxf(0.0f, sy));
    int x0 = (int)floorf(sx), y0 = (int)floorf(sy);
    int x1 = x0 + 1 < src_w ? x0 + 1 : x0;
    int y1 = y0 + 1 < src_h ? y0 + 1 : y0;
    float fx = sx - x0, fy = sy - y0;
    int out_idx = (y * dst_w + x) * 3;
    for (int c = 0; c < 3; ++c) {
        float v00 = (float)src[(y0 * src_w + x0) * 3 + c];
        float v10 = (float)src[(y0 * src_w + x1) * 3 + c];
        float v01 = (float)src[(y1 * src_w + x0) * 3 + c];
        float v11 = (float)src[(y1 * src_w + x1) * 3 + c];
        float val = (v00 * (1.0f - fx) + v10 * fx) * (1.0f - fy) + (v01 * (1.0f - fx) + v11 * fx) * fy;
        dst_rgb[out_idx + c] = (unsigned char)fminf(255.0f, fmaxf(0.0f, val));
    }
}`,

  'lib-cuda-resize': `extern "C" __global__
void tv_resize_nchw_pack(
    const unsigned char* __restrict__ src,
    float* __restrict__ dst_nchw,
    int src_w,
    int src_h,
    int dst_w,
    int dst_h
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_w || y >= dst_h) return;
    float sx = ((float)x + 0.5f) * ((float)src_w / (float)dst_w) - 0.5f;
    float sy = ((float)y + 0.5f) * ((float)src_h / (float)dst_h) - 0.5f;
    sx = fminf((float)(src_w - 1), fmaxf(0.0f, sx));
    sy = fminf((float)(src_h - 1), fmaxf(0.0f, sy));
    int x0 = (int)floorf(sx), y0 = (int)floorf(sy);
    int x1 = x0 + 1 < src_w ? x0 + 1 : x0;
    int y1 = y0 + 1 < src_h ? y0 + 1 : y0;
    float fx = sx - x0, fy = sy - y0;
    int plane = dst_w * dst_h;
    int p_out = y * dst_w + x;
    for (int c = 0; c < 3; ++c) {
        float v00 = (float)src[(y0 * src_w + x0) * 3 + c];
        float v10 = (float)src[(y0 * src_w + x1) * 3 + c];
        float v01 = (float)src[(y1 * src_w + x0) * 3 + c];
        float v11 = (float)src[(y1 * src_w + x1) * 3 + c];
        float val = (v00 * (1.0f - fx) + v10 * fx) * (1.0f - fy) + (v01 * (1.0f - fx) + v11 * fx) * fy;
        dst_nchw[c * plane + p_out] = val * (1.0f / 255.0f);
    }
}`,

  'lib-cuda-cast': `extern "C" __global__
void tv_precision_cast_f32_to_f16bits(
    const float* __restrict__ src,
    unsigned short* __restrict__ dst_f16_bits,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    unsigned int f = __float_as_uint(src[idx]);
    unsigned int sign = (f >> 16) & 0x8000u;
    int exp = (int)((f >> 23) & 0xFFu) - 127 + 15;
    unsigned int mant = f & 0x7FFFFFu;
    if (exp <= 0) {
        dst_f16_bits[idx] = (unsigned short)sign;
    } else if (exp >= 31) {
        dst_f16_bits[idx] = (unsigned short)(sign | 0x7BFFu);
    } else {
        dst_f16_bits[idx] = (unsigned short)(sign | ((unsigned int)exp << 10) | (mant >> 13));
    }
}`,

  'lib-cuda-softmax': `extern "C" __global__
void tv_softmax_rows(
    const float* __restrict__ logits,
    float* __restrict__ probs,
    int rows,
    int cols
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* row_in = logits + r * cols;
    float* row_out = probs + r * cols;
    float max_v = row_in[0];
    for (int c = 1; c < cols; ++c) {
        if (row_in[c] > max_v) max_v = row_in[c];
    }
    float sum_e = 0.0f;
    for (int c = 0; c < cols; ++c) {
        float e = expf(row_in[c] - max_v);
        row_out[c] = e;
        sum_e += e;
    }
    float inv_sum = 1.0f / fmaxf(sum_e, 1e-8f);
    for (int c = 0; c < cols; ++c) {
        row_out[c] *= inv_sum;
    }
}`,

  'lib-cuda-unpack': `extern "C" __global__
void tv_tensor_unpack_hwc(
    const float* __restrict__ src_nchw,
    unsigned char* __restrict__ dst_hwc,
    int width,
    int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    int plane = width * height;
    int p_in = y * width + x;
    int p_out = p_in * 3;
    for (int c = 0; c < 3; ++c) {
        float v = src_nchw[c * plane + p_in] * 255.0f;
        dst_hwc[p_out + c] = (unsigned char)fminf(255.0f, fmaxf(0.0f, v));
    }
}`,

  'lib-cuda-custom': DEFAULT_CUSTOM_CU_TEMPLATE,
};

export function getDefaultCudaCodeForTemplate(templateId?: string): string {
  if (templateId && CUDA_TEMPLATE_KERNELS[templateId]) {
    return CUDA_TEMPLATE_KERNELS[templateId];
  }
  return DEFAULT_CUSTOM_CU_TEMPLATE;
}
