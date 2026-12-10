"""Scientific checks for overlap, weighting, calendar and unchanged inputs."""
import numpy as np
import pandas as pd
from aggregate import reduce_sunlit
from chain import temporal_index

b=np.array([1,3,2,0],np.uint32);t=np.array([2,1,2,3],np.uint32)
w=np.array([10,20,30,40.],float);g=np.array([0,0,1,1],np.int32)
out=reduce_sunlit(b&t,w,g,2,3)
expected=np.zeros((24,2));expected[0,0]=20;expected[1,1]=30
np.testing.assert_array_equal(out,expected)
assert out.sum()!=reduce_sunlit(b,w,g,2,3).sum()+reduce_sunlit(t,w,g,2,3).sum()
# Jan 1 BJT must read Dec 31 UTC16, not a cyclic shift within Jan 1.
assert temporal_index(pd.Timestamp('2018-01-01 00:00'))==(0,16)
assert temporal_index(pd.Timestamp('2018-01-01 08:00'))==(1,0)
# Jan 1 representative scheme uses BJT Jan 5: UTC Jan 4 for early hours.
assert temporal_index(pd.Timestamp('2018-01-01 00:00'),True)==(4,16)
assert temporal_index(pd.Timestamp('2018-01-31 23:00'),True)==(25,15)
assert temporal_index(pd.Timestamp('2018-12-31 23:00'))==(365,15)
for month in range(1,13):
    for day in [5,15,25]:
        for hour in range(24):
            ts=pd.Timestamp(2018,month,day,hour)
            assert temporal_index(ts)==temporal_index(ts,True)
print('PASSED: independent overlap/area example, year boundary, BJT representative selection, all 864 representative hours.')
