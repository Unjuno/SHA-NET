"""Analytical sensitivity sweep, not hardware measurements or a chip simulator."""
import itertools, json, math
from pathlib import Path

# Illustrative scenarios only; powers are not measured or guaranteed device specs.
PROFILES = [('small',.5e12,15),('legacy',14e12,1350),('large',100e12,3000),('large_xp_like',141e12,3032)]

def evaluate(profile, bits, efficiency, transport, requests, miss, hits, deadline):
    name,rate,power=profile
    raw=rate*2.0**(-bits)
    effective=raw*efficiency
    supply=min(effective,transport)
    demand=requests*miss*hits
    # Poisson valid-hit process under uniform independent digest and independent
    # thinning. Entire chip assigned to one miss; ignores queues/transfer time.
    x=effective*deadline
    p=1-math.exp(-x)*sum(x**k/math.factorial(k) for k in range(hits)) if x<700 else 1.
    return dict(profile=name,hashes_per_s=rate,power_w=power,bits=bits,efficiency=efficiency,transport_hits_per_s=transport,requests_per_s=requests,cache_miss=miss,hits_per_miss=hits,deadline_s=deadline,ideal_hits_per_s=raw,supply_hits_per_s=supply,demand_hits_per_s=demand,capacity_ok=demand<supply,utilization=demand/supply,optimistic_isolated_deadline_probability=max(0.,min(1.,p)),continuous_asic_j_per_request=power/requests,continuous_asic_j_per_hit_at_capacity=power/supply)

def main():
    rows=[evaluate(*args) for args in itertools.product(PROFILES,[32,36,40],[.25,.5,1.],[100,1000,9090],[10,100,1000,10000],[.01,.1,1.],[1,4,16],[.01,.1,1.])]
    summary={'scenarios':len(rows),'capacity_ok':sum(r['capacity_ok'] for r in rows),'capacity_and_isolated_p95':sum(r['capacity_ok'] and r['optimistic_isolated_deadline_probability']>=.95 for r in rows),'assumptions':['Independent uniform digest; efficiency represents independent thinning; no real hardware measurements.','One or more valid hits needed per cache miss; requests are abstract model events, not LLM tokens unless explicitly mapped.','Capacity is an upper model; no queue delay, startup, job expiry, duplication correlations or host compute/power.','Deadline probability is optimistic for an isolated job, not a service-level latency guarantee.','Power and throughput profiles are illustrative. J/request assumes continuous power at the requested rate, not successful request energy.','No advantage over PRNG or conventional model is inferred.']}
    examples=[evaluate(p,32,1.,9090,1000,1.,1,.01) for p in PROFILES]+[evaluate(PROFILES[0],32,.5,1000,1000,m,k,.01) for m,k in [(.01,1),(.1,1),(1.,1),(.01,16)]]
    out=Path('results/hardware_scenarios.json');out.write_text(json.dumps({'summary':summary,'examples':examples,'rows':rows},separators=(',',':'))+'\n')
    print(json.dumps({'summary':summary,'examples':examples},indent=2))

if __name__=='__main__': main()
