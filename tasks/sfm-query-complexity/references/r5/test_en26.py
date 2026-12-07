"""Independent algebra/graph fixtures. No benchmark inputs or private data."""
import math
import os
import sys
import unittest
from decimal import Decimal as D, localcontext
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

sys.path.insert(0,str(Path(__file__).parent/"strong"))
from geometry import Barrier, GAMMA, LAM, TAU, log_delta
from decimal_geometry import DecimalBarrier
from graph import Graph, extract_arc
from solve import Session, run


def oracle(n,budget,fn):
    def raw(buf, count):
        B = np.frombuffer(buf,np.uint8).reshape(count,(n+7)//8)
        return [fn(int.from_bytes(row.tobytes(),"little")) for row in B]
    return Session(n,budget,raw)


class TestGeometry(unittest.TestCase):
    def test_decimal_backend_wide_and_finite_exponent_thin(self):
        # A regular wide step, then an artificial tiny symmetric body to exercise
        # the otherwise inaccessible binary64 exponent range, NOT an EN execution.
        with localcontext():
            bar=DecimalBarrier(2)
            b=np.array([D(1),-D(1)])/D(2).sqrt()
            self.assertTrue(bar.wide(b,lambda:None))
            self.assertGreater(bar.newton_steps,0)
            bar=DecimalBarrier(2)
            bar.V=np.array([b,-b])
            bar.rho=np.array([bar.delta*bar.gamma.sqrt()/4]*2)
            bar.center(lambda:None)
            self.assertFalse(bar.wide(b,lambda:None))
            np.testing.assert_equal(bar.certificate_weights(np.array([D(1)]*2),np.array([D(1)]*2)),
                                    np.array([D("0.5")]*2))
            self.assertEqual(len(bar.V),2)

    def test_barrier_against_literal_eq11(self):
        rng = np.random.default_rng(16)
        n = 5
        b = Barrier(n)
        b.V = rng.normal(size=(8,n))
        b.V /= np.linalg.norm(b.V,axis=1)[:,None]
        b.rho = np.ones(8)*1.5
        for reduced in (False,True):
            J = np.linalg.qr(rng.normal(size=(n,3)))[0] if reduced else np.eye(n)
            b.J = J if reduced else None
            x = rng.uniform(-0.15,0.15,J.shape[1])
            V = np.vstack([np.eye(n), -np.eye(n), b.V])
            s = np.r_[np.ones(2*n), b.rho] - V @ J @ x
            A = V / s[:,None]
            H = A.T @ A
            Pi = A @ np.linalg.solve(H,A.T)
            g = (A@J).T @ (Pi.diagonal()+LAM)
            Hess = (A@J).T @ (np.diag(3*Pi.diagonal()+LAM)-2*Pi**2) @ (A@J)
            aux,HS,gs = b.data(x)
            np.testing.assert_allclose(HS,J.T@H@J,atol=2e-15)
            np.testing.assert_allclose(gs,g,atol=2e-15)
            np.testing.assert_allclose(b.hessian(aux),Hess,atol=2e-15)

    def test_wide_and_projected_center(self):
        b = Barrier(3)
        v = np.array([1.,1.,-2.])/math.sqrt(6)
        self.assertTrue(b.wide(v,lambda:None))
        self.assertAlmostEqual(b.rho[0],(2*GAMMA)**-0.5)
        g = Graph(3)
        self.assertFalse(g.insert(0,1))
        self.assertTrue(g.insert(1,0))
        J = g.basis()
        b.contract(J,lambda:None)
        _,H,grad=b.data(b.x)
        self.assertLessEqual(grad@np.linalg.solve(H,grad),TAU**2)
        np.testing.assert_array_equal(b.V,v[None,:])  # permanent original-space row
        self.assertLess(log_delta(160),math.log(np.nextafter(0.,1.)))


class TestCombinatorial(unittest.TestCase):
    def test_partial_chain_uses_new_record_and_charges_once(self):
        # A proper prefix attaining a new record before the chain can be completed.
        n = 6
        s = oracle(n,n+4,lambda m: -8. if m==3 else 0.)
        self.assertEqual(run(s),"budget")
        self.assertEqual((s.used,s.witness,s.m),(10,3,-8.))
        self.assertEqual(s.stats["wide"],0)

    def test_slide_then_difference(self):
        s = oracle(4,100,lambda m:{1:3.,3:-2.,7:4.}.get(m,0.))
        s.values([0,15])
        a,_ = Graph(4).separation(s,np.zeros(4))
        np.testing.assert_equal(a,[5.,-5.,6.,-6.])
        self.assertEqual((s.m,s.witness),(-2.,3))

    def test_full_schedule_on_constant(self):
        for n in (1,9):
            s=oracle(n,None,lambda m:17.)
            self.assertIn(run(s),{"zero_greedy","one_block"})
            self.assertEqual(s.m,17.)

    def test_decimal_full_and_budgeted_witness(self):
        with localcontext():
            for fn,budget,expected in [(lambda m:9.,None,"zero_greedy"),
                                       (lambda m:float(m.bit_count()*(4-m.bit_count())),8,"budget")]:
                s=oracle(4,budget,fn)
                s.real=D
                self.assertEqual(run(s),expected)
                self.assertIsInstance(s.m,D)

    def test_transitive_calibration_and_contraction(self):
        g=Graph(5)
        s=oracle(5,None,lambda m:float(m.bit_count()*(5-m.bit_count())))
        s.values([0,31])
        g.calibrate(s)
        a,order=g.separation(s,np.zeros(5))
        g.store(a,order,s.m,np.linalg.norm(a))
        for u,v,merged in [(0,1,False),(1,2,False),(2,0,True)]:
            self.assertEqual(g.insert(u,v),merged)
        self.assertEqual(g.blocks,(7,8,16))
        g.calibrate(s)
        self.assertEqual(g.A,[24,23,15])
        np.testing.assert_equal(g.rows[0].ancestor_sum, [a[:3].sum()]*3+list(a[3:]))
        np.testing.assert_equal(g.rows[0].current,[a[:3].sum(),*a[3:]])
        self.assertEqual(g.rows[0].blocks,(1,2,4,8,16))

    def test_greedy_and_graph_extraction(self):
        # f=1 on proper sets; only endpoints minimize it, so any arc is sound.
        for graph_term,real in ((False,float),(True,float),(False,D),(True,D)):
            g=Graph(3,real)
            s=oracle(3,None,lambda m:float(0<m<7))
            s.real=real
            s.values([0,7])
            g.calibrate(s)
            if graph_term:
                g.insert(0,1)
                g.calibrate(s)
            for w in (np.array([2.,0.,1.]),np.array([0.,2.,1.])):
                a,order=g.separation(s,w)
                g.store(a,order,s.m,np.linalg.norm(a))
            alpha=np.array([real("0.501"),real("0.499")])
            y=alpha@np.array([r.a for r in g.rows])
            theta=sum(p for p,r in zip(alpha,g.rows) if r.order is not None)
            q=s.used
            u,z=extract_arc(g,s,g.rows,alpha,y,theta,np.sum(np.abs(y))/2,0)
            self.assertTrue(g.A[z] & g.blocks[u])
            if graph_term:
                self.assertEqual((u,z),(1,0))
                self.assertEqual(s.used,q)
                self.assertTrue(g.insert(u,z))
                np.testing.assert_equal(g.rows[1].current,0)


if __name__=="__main__":
    unittest.main()
