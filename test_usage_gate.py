import time, unittest
import usage_gate as g

class Mem:
    def __init__(s): s.d={}
    def _roll(s,k,now):
        v=s.d.get(k)
        if not v or now-v[0]>=g.WINDOW_SECONDS: v=[now,0]
        s.d[k]=v; return v
    def reserve(s,k,lim,now):
        v=s._roll(k,now)
        if v[1]<lim: v[1]+=1; return True,v[1]
        return False,v[1]
    def force_increment(s,k,cap,now):
        v=s._roll(k,now)
        if v[1]<cap: v[1]+=1; return True,v[1]
        return False,v[1]
    def refund(s,k,now):
        v=s._roll(k,now); v[1]=max(0,v[1]-1)
    credits={}
    def consume_credit(s,uid):
        c=s.credits.get(uid,0)
        if c<=0: return False,0
        s.credits[uid]=c-1; return True,c-1
    def refund_credit(s,uid): s.credits[uid]=s.credits.get(uid,0)+1

class T(unittest.TestCase):
    def setUp(s):
        s.m=Mem(); g.set_store_for_tests(s.m); g._premium_cache.clear()
        s.prem=set(); g.verify_token=lambda a: (a.split()[1] if a else None)
        g.is_premium=lambda uid,now=None: uid in s.prem
        g.ENFORCE=True; g.FAIL_OPEN=True
    def test_free_then_402(s):
        r=g.reserve("Bearer u1","1.1.1.1",100); assert r.reserved
        with s.assertRaises(g.GateError) as c: g.reserve("Bearer u1","1.1.1.1",101)
        assert c.exception.status==402 and c.exception.code=="limit_reached"
    def test_survives_reinstall_same_uid(s):  # state is server side, keyed by uid
        g.reserve("Bearer u1","a",100)
        with s.assertRaises(g.GateError): g.reserve("Bearer u1","other-ip",5000)
    def test_window_resets_after_24h(s):
        g.reserve("Bearer u1","a",100)
        r=g.reserve("Bearer u1","a",100+g.WINDOW_SECONDS+1); assert r.reserved
    def test_premium_unlimited_until_cap(s):
        s.prem.add("p"); g.PREMIUM_DAILY_CAP=3
        for i in range(3): assert g.reserve("Bearer p","a",100+i)
        with s.assertRaises(g.GateError) as c: g.reserve("Bearer p","a",200)
        assert c.exception.status==429
    def test_refund(s):
        r=g.reserve("Bearer u2","a",100); g.refund(r,101)
        assert g.reserve("Bearer u2","a",102).reserved
    def test_guest_per_ip(s):
        g.GUEST_DAILY_LIMIT=2
        for i in range(2): g.reserve(None,"9.9.9.9",100+i)
        with s.assertRaises(g.GateError) as c: g.reserve(None,"9.9.9.9",110)
        assert c.exception.status==402
        assert g.reserve(None,"8.8.8.8",111).reserved
    def test_fail_open_and_closed(s):
        class Boom(Mem):
            def reserve(*a): raise RuntimeError("x")
        g.set_store_for_tests(Boom())
        assert g.reserve("Bearer u","a",1).reserved is False
        g.FAIL_OPEN=False
        with s.assertRaises(g.GateError) as c: g.reserve("Bearer u","a",1)
        assert c.exception.status==503
    def test_dry_run(s):
        g.ENFORCE=False; g.reserve("Bearer u9","a",1)
        assert g.reserve("Bearer u9","a",2).reserved is False
    def test_teaser_requested_guest_no_free_use(s):
        r=g.reserve(None,"7.7.7.7",100,want_teaser=True); assert r.locked and r.key.startswith("t_")
        assert g.reserve(None,"7.7.7.7",101).reserved and not g.reserve(None,"7.7.7.7",101).locked
    def test_teaser_cap(s):
        g.TEASER_DAILY_CAP=2
        for i in range(2): assert g.reserve("Bearer t1","a",100+i,want_teaser=True).locked
        with s.assertRaises(g.GateError) as c: g.reserve("Bearer t1","a",110,want_teaser=True)
        assert c.exception.status==402
        g.TEASER_DAILY_CAP=10
    def test_premium_ignores_teaser(s):
        s.prem.add("pp"); r=g.reserve("Bearer pp","a",100,want_teaser=True)
        assert r.premium and not r.locked
    def test_credit_used_over_limit_and_refund(s):
        s.m.credits={"c1":1}
        g.reserve("Bearer c1","a",100)                  # free use
        r=g.reserve("Bearer c1","a",101); assert r.credit and r.credits_left==0 and not r.locked
        g.refund(r); assert s.m.credits["c1"]==1
    def test_credit_beats_teaser(s):
        s.m.credits={"c2":2}
        r=g.reserve("Bearer c2","a",100,want_teaser=True); assert r.credit and not r.locked
    def test_enforced_no_teaser_flag_still_402_for_app(s):
        g.TEASER_ON_LIMIT=False
        g.reserve("Bearer a1","a",100)
        with s.assertRaises(g.GateError): g.reserve("Bearer a1","a",101)
    def test_teaser_on_limit_env(s):
        g.TEASER_ON_LIMIT=True
        g.reserve("Bearer a2","a",100)
        assert g.reserve("Bearer a2","a",101).locked
        g.TEASER_ON_LIMIT=False
if __name__ == "__main__":
    unittest.main(verbosity=1)
