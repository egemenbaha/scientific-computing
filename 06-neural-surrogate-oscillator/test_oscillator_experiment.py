import unittest

import numpy as np

from oscillator_experiment import (exact, focus_training, metrics, sample_points,
                                   split_parameters, trajectory_points)


class EvaluationTests(unittest.TestCase):
    def test_splits_are_deterministic_and_disjoint(self):
        training = sample_points(np.random.default_rng(42), 60)
        validation, test = split_parameters(training, count=8)
        second_validation, second_test = split_parameters(training, count=8)
        np.testing.assert_array_equal(validation, second_validation)
        np.testing.assert_array_equal(test, second_test)
        groups = [set(map(tuple, values)) for values in (training[:, 1:], validation, test)]
        self.assertEqual(len(groups[1]), 8)
        self.assertEqual(len(groups[2]), 8)
        self.assertTrue(all(not groups[i] & groups[j] for i, j in ((0, 1), (0, 2), (1, 2))))

    def test_trajectory_grid_keeps_parameters_fixed(self):
        triples = np.array([[1, .4, 4], [.5, .2, 2]], dtype=np.float32)
        times = np.array([0, .2, .5], dtype=np.float32)
        points = trajectory_points(triples, times).reshape(2, 3, 4)
        np.testing.assert_array_equal(points[:, :, 0], np.tile(times, (2, 1)))
        np.testing.assert_array_equal(points[:, :, 1:], np.repeat(triples[:, None], 3, axis=1))
        np.testing.assert_allclose(exact(points[:, 0]), 1.0)

    def test_focused_sampling_preserves_size_and_held_out_groups(self):
        points = sample_points(np.random.default_rng(42), 24000)
        focused = focus_training(points, 4242)
        self.assertEqual(points.shape, focused.shape)
        np.testing.assert_array_equal(points[:19200], focused[:19200])
        t, m, c, k = focused[19200:].T
        self.assertTrue(np.all(t >= 3.5))
        self.assertTrue(np.all(k / m - (c / (2 * m)) ** 2 >= 4))
        for uniform_group, focused_group in zip(split_parameters(points), split_parameters(focused)):
            np.testing.assert_array_equal(uniform_group, focused_group)

    def test_metrics_distinguish_average_and_worst_case(self):
        self.assertEqual(metrics(np.array([0., -3., 0., 0.])),
                         {"mae_m": .75, "rmse_m": 1.5, "max_error_m": 3.})


if __name__ == "__main__":
    unittest.main()
