import hashlib,struct,unittest
import numpy as np
import torch
from experiments.hit_memory import FeatureBank,sha_hit,nonce_start,HashCount,ExactCount,SparseLM,CompactLM,train_neural

class HitMemoryTests(unittest.TestCase):
    def test_hit(self):
        seed,order,key,bits=1,2,123,4
        n,q=sha_hit(seed,order,key,nonce_start(seed,order,key),bits)
        p=hashlib.shake_256(struct.pack('<IBI',seed,order,key)).digest(76)
        d=hashlib.sha256(hashlib.sha256(p+struct.pack('<I',n)).digest()).digest()
        self.assertLess(int.from_bytes(d,'little'),1<<(256-bits));self.assertGreater(q,0)
    def test_cache_and_banks(self):
        keys=np.array([[2,258,65794],[2,514,131586],[2,258,65794]],dtype=np.int64)
        for mode in ('sha','prng'):
            b=FeatureBank(mode,0,8,4);x,t=b.features(keys);z,t2=b.features(keys)
            np.testing.assert_array_equal(x,z);np.testing.assert_array_equal(x[0],x[2]);self.assertEqual(t2['misses'],0);self.assertEqual(t['misses'],5)
            for j in range(6):self.assertTrue(((x[:,j]>=j*8)&(x[:,j]<(j+1)*8)).all())
    def test_probabilities(self):
        keys=np.array([[1,1,1],[2,2,2],[1,1,1]],dtype=np.int64);y=np.array([4,5,4]);f,_=FeatureBank('prng',0,8,4).features(keys)
        for m,x in ((HashCount(f,y,8,8),f),(ExactCount(keys,y,8),keys)):
            p=m.predict(x);np.testing.assert_allclose(p.sum(-1),1.);self.assertTrue((p>0).all());self.assertGreater(p[0,4],p[0,5])
        p=ExactCount(keys,y,8).predict(np.array([[7,7,7]]));np.testing.assert_allclose(p.sum(-1),1.)
    def test_learning(self):
        y=np.array([1,2,1,2]);x,_=FeatureBank('prng',1,8,4).features(np.array([[1,1,1],[2,2,2],[1,1,1],[2,2,2]]))
        for compact in (False,True):
            m,_=train_neural(x,y,8,0,20,4,.05,compact);o=m(torch.from_numpy(x));self.assertTrue(torch.isfinite(o).all());self.assertTrue(torch.equal(o.argmax(-1),torch.from_numpy(y)))
if __name__=='__main__':unittest.main()
