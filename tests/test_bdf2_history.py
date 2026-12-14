import unittest
import numpy as np
from eonmesh.bdf2_history import validate_chain, endpoint_rate


def fixture():
    times = np.array([.1,.2,.35])
    def field(t):
        return np.full((4,10),t*t), np.full((4,3),t*t)
    states = []
    for t,prev in zip(times,[0.,.1,.2]):
        x,d = field(t); p,q = field(prev)
        states.append(dict(physical=x,solid_displacement=d,previous_physical=p,previous_displacement=q))
    return states,[1,2,3],times,[.1,.1,.15]


class HistoryTests(unittest.TestCase):
    def test_variable_step_quadratic_and_immutable_inputs(self):
        states,steps,times,dts=fixture()
        before=[{k:v.copy() for k,v in s.items()} for s in states]
        oldest=validate_chain(states,steps,times,dts)
        np.testing.assert_allclose(endpoint_rate(states[-1],oldest,dts[-1],dts[-2]),.7,atol=1e-14)
        for a,b in zip(states,before):
            for k in a:np.testing.assert_array_equal(a[k],b[k])

    def test_wrong_link_rejected(self):
        for key in ('previous_physical','previous_displacement'):
            states,steps,times,dts=fixture()
            states[2][key][0,0] += 1e-15
            with self.assertRaisesRegex(ValueError,'history link'):
                validate_chain(states,steps,times,dts)

    def test_missing_or_reordered_history_and_clock(self):
        states,steps,times,dts=fixture()
        for args in ((states[1:],steps[1:],times[1:],dts[1:]),
                     (states,[1,3,4],times,dts), (states,steps,times,[.1,.1,.1])):
            with self.assertRaises(ValueError):validate_chain(*args)
        with self.assertRaises(ValueError):endpoint_rate(states[-1],states[0],.15,0.)

    def test_invalid_fields_rejected(self):
        states,steps,times,dts=fixture()
        states[0]['physical'][0,0]=np.nan
        with self.assertRaisesRegex(ValueError,'invalid accepted'):
            validate_chain(states,steps,times,dts)


if __name__=='__main__':unittest.main()
