# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.
"""Lower static dense Relax products through the TIRx SME tile instruction."""

from tvm import relax
from tvm_tirx.ir import IntImm
from tvm_tirx.script import tirx as T


def try_matmul(bb, call):
    """Return a call to an SME kernel, or None to keep generic TE legalization."""
    a, b = call.args
    if not hasattr(T, "sme"):
        return None
    if any(not isinstance(t.ty.shape, relax.ShapeExpr) or len(t.ty.shape) != 2 for t in (a, b)):
        return None
    m, k = a.ty.shape
    bk, n = b.ty.shape
    if not all(isinstance(d, IntImm) for d in (m, n, k, bk)) or int(k) != int(bk):
        return None
    lhs, rhs, out = (str(t.ty.dtype) for t in (a, b, call))
    if not T.sme.supports_gemm(bb.target, int(m), int(n), int(k), lhs, rhs, out):
        return None

    attrs = T.sme.attributes()
    # Keep the stateful ZA region opaque to generic operator fusion.
    attrs.update({"tirx.noalias": True, "tirx.is_scheduled": 1, "op_pattern": 8})

    @T.function(private=True)
    def kernel(A: T.Tensor((m, k), lhs), B: T.Tensor((k, n), rhs), C: T.Tensor((m, n), out)):
        T.func_attr(attrs)
        T.evaluate(T.sme.gemm(C, A, B))

    gvar = bb.add_func(kernel, "arm_sme_matmul")
    return relax.call_tir(gvar, [a, b], ty_args=[call.ty])
