/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *    http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

/* Reuse the original wrapper, configuration and packing code unchanged. */
#define main reference_main
#include ZAS_PROGRAM
#undef main
#include <tvm/ffi/c_api.h>

__arm_locally_streaming int streaming_lanes(void) { return svcntw(); }

void prepare(float* weights) {
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#ifndef STAR
  memcpy(kern, weights, sizeof(kern));
#if KR > 1
  prepare_pad_w(pw, kern);
#endif
#endif
}

static double seconds(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}

double measure(TVMFFISafeCallType fn, float* src, float* weights, float* dst, int n, int stride,
               int weight_rows, int weight_cols, double window) {
#ifdef STAR
  const int height = n + 2 * RADIUS;
  const int out_height = height;
  const int out_width = stride;
#else
  const int height = n + 2 * KR;
  const int out_height = n;
  const int out_width = n;
#endif
  int64_t shapes[3][2] = {{height, stride}, {weight_rows, weight_cols}, {out_height, out_width}};
  int64_t strides[3][2] = {{stride, 1}, {weight_cols, 1}, {out_width, 1}};
  float* data[3] = {src, weights, dst};
  DLTensor tensors[3] = {0};
  TVMFFIAny args[3] = {0};
  TVMFFIAny result = {0};
  for (int i = 0; i < 3; ++i) {
    tensors[i].device.device_type = kDLCPU;
    tensors[i].dtype = (DLDataType){kDLFloat, 32, 1};
    tensors[i].ndim = 2;
    tensors[i].shape = shapes[i];
    tensors[i].strides = strides[i];
    tensors[i].data = data[i];
    args[i].type_index = kTVMFFIDLTensorPtr;
    args[i].v_ptr = &tensors[i];
  }
  int count = 0;
  double start = seconds(), elapsed;
  do {
    if (fn) {
      if (fn(NULL, args, 3, &result) != 0) return -1;
    } else {
#ifdef STAR
      w_zastencil(src, weights, dst, height, height, stride);
#else
      w_zastencil(src, dst, n, stride);
#endif
    }
    count++;
    elapsed = seconds() - start;
  } while (elapsed < window);
  return elapsed * 1e6 / count;
}
