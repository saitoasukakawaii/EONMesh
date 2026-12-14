import unittest
from importlib.util import find_spec

import numpy as np

from eonmesh.target_pressure_projection import project_endpoint
from eonmesh.stabilized_pressure_projection import PressureCompatibilityError


@unittest.skipUnless(find_spec('scipy'), 'requires sparse solve')
class TargetPressureTests(unittest.TestCase):
    def setUp(self):
        self.x = np.vstack((np.zeros(3), np.eye(3), [0., 0., -1.]))
        self.t = np.array([[0, 1, 2, 3], [0, 2, 1, 4]])
        self.r = np.array([10, 20])
        self.acc = np.array([.2, -.1, .4])
        def field(time):
            p = np.zeros((5, 10))
            p[:4, :3] = time*time*self.acc
            p[:, 3] = [1., -2., 3., 4., 7.]
            p[:, 7:10] = 2*time
            return p
        self.old = dict(physical=field(.1), solid_displacement=np.zeros((5, 3)))
        self.state = dict(physical=field(.35), previous_physical=field(.2),
                          solid_displacement=np.zeros((5, 3)), previous_displacement=np.zeros((5, 3)))

    def project(self):
        return project_endpoint(self.x, self.t, self.r, self.state, self.old, .15, .1,
                                density=1.3, tau=.05)

    def test_real_variable_step_rate_and_immutable_state(self):
        before = {k:v.copy() for k,v in self.state.items()}
        older = {k:v.copy() for k,v in self.old.items()}
        out, rate, report = self.project()
        np.testing.assert_allclose(rate[:4,:3], np.tile(.7*self.acc,(4,1)), atol=1e-14)
        expected = -1.3*.7*(self.x[:4]@self.acc)
        expected += np.mean(before['physical'][:4,3]-expected)
        np.testing.assert_allclose(out['physical'][:4,3], expected, atol=1e-13)
        for k in before:
            np.testing.assert_array_equal(self.state[k],before[k])
            if k != 'physical':np.testing.assert_array_equal(out[k],before[k])
        for k in older:np.testing.assert_array_equal(self.old[k],older[k])
        np.testing.assert_array_equal(out['physical'][:,[0,1,2,4,5,6,7,8,9]],
                                      before['physical'][:,[0,1,2,4,5,6,7,8,9]])
        self.assertEqual(out['physical'][4,3],7.)
        self.assertLess(report['residual_after'],1e-13)
        self.assertFalse(report['native_restart_compatible'])

    def test_missing_or_invalid_history_rejected(self):
        del self.old['solid_displacement']
        with self.assertRaisesRegex(ValueError,'history schema'):self.project()
        self.old['solid_displacement']=np.zeros((5,3))
        self.old['physical'][0,0]=np.nan
        with self.assertRaisesRegex(ValueError,'history field'):self.project()

    def test_incompatible_flux_rejected(self):
        self.state['physical'][:4,:3] += self.x[:4]
        with self.assertRaises(PressureCompatibilityError):self.project()


if __name__=='__main__':unittest.main()
