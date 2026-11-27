"""Run with PYTHONPATH=. python test/test_rotation_from_vectors.py."""

import unittest

import numpy as np
import torch

import utils3d


class RotationFromVectorsTest(unittest.TestCase):
    def check_rotation(self, v1, v2, dtype):
        v1, v2 = np.asarray(v1, dtype=dtype), np.asarray(v2, dtype=dtype)
        tolerance = 2e-6 if dtype == np.float32 else 2e-12
        with np.errstate(all='raise'):
            expected = utils3d.np.rotation_matrix_from_vectors(v1, v2)
        self.assertEqual(expected.dtype, dtype)
        a, b = np.broadcast_arrays(v1 / np.linalg.norm(v1, axis=-1, keepdims=True), v2 / np.linalg.norm(v2, axis=-1, keepdims=True))
        self.assertEqual(expected.shape, a.shape[:-1] + (3, 3))
        np.testing.assert_allclose((expected @ a[..., None])[..., 0], b, atol=tolerance, rtol=tolerance)
        np.testing.assert_allclose(expected @ np.swapaxes(expected, -1, -2), np.broadcast_to(np.eye(3), expected.shape), atol=tolerance, rtol=tolerance)
        np.testing.assert_allclose(np.linalg.det(expected), 1, atol=tolerance, rtol=tolerance)
        for device in (['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu']):
            result = utils3d.pt.rotation_matrix_from_vectors(torch.as_tensor(v1, device=device), torch.as_tensor(v2, device=device))
            self.assertEqual(result.device.type, device)
            self.assertEqual(result.dtype, torch.from_numpy(v1).dtype)
            np.testing.assert_allclose(result.cpu().numpy(), expected, atol=tolerance, rtol=tolerance)
        return expected

    def test_parallel_antiparallel_and_general_directions(self):
        for dtype in (np.float32, np.float64):
            for a, b in (
                ([0, 0, 2], [0, 0, 5]),
                ([0, 0, -2], [0, 0, 5]),
                ([2, -3, 4], [-4, 6, -8]),
                ([1, 0, 0], [0, -2, 0]),
                ([2, -3, 4], [5, 1, -2]),
                ([0, 0, -1], [1e-4, 0, 1]),
                ([0, 0, -1], [1e-8, 0, 1]),
            ):
                with self.subTest(dtype=dtype, a=a, b=b):
                    self.check_rotation(a, b, dtype)

    def test_broadcast_batches(self):
        rng = np.random.default_rng(12)
        for dtype in (np.float32, np.float64):
            self.check_rotation(rng.normal(size=(4, 1, 3)), rng.normal(size=(1, 7, 3)), dtype)
            self.check_rotation([0, 0, 1], [[0, 0, 1], [0, 0, -1], [1, 0, 0]], dtype)
            self.check_rotation(np.empty((0, 3)), [0, 0, 1], dtype)

    def test_identity_and_shortest_arc(self):
        for dtype in (np.float32, np.float64):
            rotation = self.check_rotation([0, 0, 1], [0, 0, 1], dtype)
            np.testing.assert_array_equal(rotation, np.eye(3))
            a, b = np.array([1., 2., 3.]), np.array([-2., 3., 1.])
            rotation = self.check_rotation(a, b, dtype)
            cosine = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
            np.testing.assert_allclose((np.trace(rotation) - 1) / 2, cosine, atol=2e-6)

    def test_near_antiparallel_arbitrary_orientations(self):
        rng = np.random.default_rng(0)
        a = rng.normal(size=(1000, 3))
        a /= np.linalg.norm(a, axis=-1, keepdims=True)
        b = -a + rng.normal(size=a.shape) * np.geomspace(1e-9, .1, len(a))[:, None]
        for dtype in (np.float32, np.float64):
            x, y = a.astype(dtype), b.astype(dtype)
            x /= np.linalg.norm(x, axis=-1, keepdims=True)
            y /= np.linalg.norm(y, axis=-1, keepdims=True)
            tolerance = 2e-6 if dtype == np.float32 else 2e-12
            # Near opposition the axis is ill-conditioned; compare geometric invariants, not backend matrix equality.
            for device in (['numpy', 'cpu', 'cuda'] if torch.cuda.is_available() else ['numpy', 'cpu']):
                if device == 'numpy':
                    rotation = utils3d.np.rotation_matrix_from_vectors(x, y)
                else:
                    rotation = utils3d.pt.rotation_matrix_from_vectors(torch.tensor(x, device=device), torch.tensor(y, device=device)).cpu().numpy()
                np.testing.assert_allclose((rotation @ x[..., None])[..., 0], y, atol=tolerance, rtol=tolerance)
                np.testing.assert_allclose(rotation @ rotation.swapaxes(-1, -2), np.broadcast_to(np.eye(3), rotation.shape), atol=tolerance, rtol=tolerance)
                np.testing.assert_allclose(np.linalg.det(rotation), 1, atol=tolerance, rtol=tolerance)

    def test_gradients(self):
        a = torch.tensor([1., 2., 3.], dtype=torch.float64, requires_grad=True)
        b = torch.tensor([-2., 3., 1.], dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(utils3d.pt.rotation_matrix_from_vectors, (a, b)))
        for sign in (-1., 1.):
            a = torch.tensor([0., 0., 1.], requires_grad=True)
            b = torch.tensor([0., 0., sign], requires_grad=True)
            utils3d.pt.rotation_matrix_from_vectors(a, b).sum().backward()
            self.assertTrue(torch.isfinite(a.grad).all() and torch.isfinite(b.grad).all())

    def test_invalid_directions(self):
        for values in ([0., 0., 0.], [np.nan, 0., 1.], [np.inf, 0., 1.], [1., 2.]):
            a, b = np.asarray(values), np.array([0., 0., 1.])
            with self.assertRaises(ValueError):
                utils3d.np.rotation_matrix_from_vectors(a, b)
            with self.assertRaises(ValueError):
                utils3d.pt.rotation_matrix_from_vectors(torch.from_numpy(a), torch.from_numpy(b))


if __name__ == '__main__':
    unittest.main()
