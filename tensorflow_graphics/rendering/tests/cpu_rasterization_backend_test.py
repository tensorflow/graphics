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
      dict(
          testcase_name='large_positive_index',
          num_vertices=1,
          triangles=[[0, 0, 100000000]],
      ),
      dict(
          testcase_name='off_by_one_upper_bound',
          num_vertices=3,
          triangles=[[0, 1, 3]],
      ),
      dict(
          testcase_name='negative_index',
          num_vertices=3,
          triangles=[[-1, 0, 1]],
      ),
      dict(
          testcase_name='int32_min_index',
          num_vertices=3,
          triangles=[[-2147483648, 0, 1]],
      ),
      dict(
          testcase_name='int32_max_index',
          num_vertices=3,
          triangles=[[0, 1, 2147483647]],
      ),
      dict(
          testcase_name='zero_vertices_with_triangle',
          num_vertices=0,
          triangles=[[0, 0, 0]],
      ),
      dict(
          testcase_name='second_triangle_out_of_bounds',
          num_vertices=3,
          triangles=[[0, 1, 2], [0, 3, 1]],
      ),
  )
  def test_rasterizer_out_of_bounds_vertex_index_raises(
      self, num_vertices, triangles
  ):
    vertices = tf.zeros([1, num_vertices, 3], dtype=tf.float32)
    triangles_tensor = tf.constant(triangles, dtype=tf.int32)
    view_projection_matrix = tf.expand_dims(tf.eye(4), axis=0)
    with self.assertRaisesRegex(
        tf.errors.InvalidArgumentError, 'out of bounds'
    ):
      frame_buffer = rasterization_backend.rasterize(
          vertices,
          triangles_tensor,
          view_projection_matrix,
          (4, 4),
          enable_cull_face=False,
          num_layers=1,
          backend=self._backend,
      )
      self.evaluate(frame_buffer.triangle_id)


if __name__ == '__main__':
  test_case.main()
