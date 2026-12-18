"""Near-static straight-line wheel odometry, valid only on flat no-slip terrain."""
import math
class Park:
    def __init__(self):
        self.reset()
    def reset(self):
        self.origin=None
    def correction(self,d,active):
        if not active:
            self.reset()
            return 0.
        r=d.xmat[1].reshape(3,3)
        pitch=math.atan2(-r[2,0],math.hypot(r[2,1],r[2,2]))
        phi=pitch+.5*(d.qpos[8]+d.qpos[10]-d.qpos[7]-d.qpos[9])
        if self.origin is None:self.origin=phi
        return min(.12,max(-.12,-.13*(phi-self.origin)))
