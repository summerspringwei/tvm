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
"""Check automatic SME selection, fallback and Relax VM execution."""

import numpy as np
import pytest

import tvm
import tvm_tirx as tx
from tvm import relax
from tvm.relax import script as R
from tvm_tirx.codegen import llvm

pytestmark = pytest.mark.skipif(
    (llvm.version_major(allow_none=True) or 0) < 19
    or not llvm.backend_enabled("aarch64-linux-gnu"),
    reason="Requires LLVM 19+ with AArch64",
)


def _module(dtype="float32", out="float32", batch=()):
    @tx.script.ir_module
    class Module:
        @R.function
        def main(
            x: R.Tensor((*batch, 23, 13), dtype), y: R.Tensor((*batch, 13, 31), dtype)
        ) -> R.Tensor((*batch, 23, 31), out):
            return R.matmul(x, y, out_dtype=out)

    return Module


@pytest.mark.parametrize(
    "feature,dtype,out,batch,expected",
    [
        ("+sme", "float32", "float32", (), True),
        ("+sme", "float16", "float32", (), True),
        ("+sme", "int8", "int32", (), True),
        ("+sme2", "int16", "int32", (), True),
        ("+sme", "int16", "int32", (), False),
        ("+sme", "float16", "float16", (), False),
        ("+neon", "float32", "float32", (), False),
        ("+sme", "float32", "float32", (2,), False),
    ],
)
def test_selection(feature, dtype, out, batch, expected):
    target = tx.target.Target({"kind": "llvm", "mtriple": "aarch64-linux-gnu", "mattr": [feature]})
    lowered = relax.transform.LegalizeOps(target=target)(_module(dtype, out, batch))
    assert ("arm_sme_matmul" in lowered) == expected
    if expected:
        assert lowered["arm_sme_matmul"].attrs["aarch64_pstate_za"] == "new"


def test_native_vm():
    host = tx.target.Target(
        {"kind": "llvm", "mtriple": llvm.get_system_triple(), "mcpu": llvm.get_system_cpu()}
    )
    if not host.features.has_sme:
        pytest.skip("Requires a native SME CPU")
    mod = _module()
    assert "arm_sme_matmul" in relax.transform.LegalizeOps(target=host)(mod)
    vm = relax.VirtualMachine(tvm.compile(mod, target=host), tx.runtime.cpu())
    rng = np.random.default_rng(42)
    x = rng.standard_normal((23, 13), dtype=np.float32)
    y = rng.standard_normal((13, 31), dtype=np.float32)
    z = vm["main"](tx.runtime.tensor(x), tx.runtime.tensor(y))
    np.testing.assert_allclose(z.numpy(), x @ y, atol=1e-5, rtol=1e-5)
