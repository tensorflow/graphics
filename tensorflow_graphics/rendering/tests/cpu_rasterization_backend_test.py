# Copyright 2020 The TensorFlow Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for the rasterization_backend."""

from absl.testing import parameterized
import tensorflow as tf
from tensorflow_graphics.rendering import rasterization_backend
from tensorflow_graphics.rendering.tests import rasterization_backend_test_base
from tensorflow_graphics.util import test_case


class CPURasterizationBackendTest(
    rasterization_backend_test_base.RasterizationBackendTestBase):

  def setUp(self):
    super(CPURasterizationBackendTest, self).setUp()
    self._backend = rasterization_backend.RasterizationBackends.CPU

  @parameterized.named_parameters(
      ('negative_index', 3, [[-1, 0, 1]]),
      ('int32_min_index', 3, [[-2147483648, 0, 1]]),
      ('int32_max_index', 3, [[0, 1, 2147483647]]),
      ('zero_vertices_with_triangle', 0, [[0, 0, 0]]),
      ('off_by_one_second_triangle', 3, [[0, 1, 2], [0, 3, 1]]),
  )
  def test_rasterizer_out_of_bounds_vertex_index_raises(
      self, num_vertices, triangles
  ):
    with self.assertRaisesRegex(
        tf.errors.InvalidArgumentError, 'out of bounds'
    ):
      frame_buffer = rasterization_backend.rasterize(
          tf.zeros([1, num_vertices, 3], dtype=tf.float32),
          tf.constant(triangles, dtype=tf.int32),
          tf.eye(4, batch_shape=[1]),
          (4, 4),
          enable_cull_face=False,
          num_layers=1,
          backend=self._backend,
      )
      self.evaluate(frame_buffer.triangle_id)


if __name__ == '__main__':
  test_case.main()
