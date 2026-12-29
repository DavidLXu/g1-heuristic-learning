# g1-heuristic-learning

An **816-byte** closed-loop, arrow-key playable locomotion controller (weights included, zero neural networks) for the **29-DoF Unitree G1** humanoid in MuJoCo — stand, walk, aerial sprint, smooth brake, reverse, and 360° turns in one continuous run.

<p align="center">
  <a href="https://davidlxu.github.io/g1-heuristic-learning/"><strong>▶ Play Live in Browser (MuJoCo WebAssembly)</strong></a>
</p>

<p align="center">
  <img src="demo.gif" width="520" alt="816-byte closed-loop Unitree G1 omnidirectional controller in MuJoCo" />
</p>

```python
from numpy import*
C=clip;Z=lambda x:C(x,0,1);g=r_[1,-1];q,x,y,z=d.qpos[3:7];U=q-1j*z;x,y,X,Y=(U*r_[2*x+2j*y,d.qvel[:2]@[U,1j*U]]).view('d')
a,B,u,A,m,f,j,n,Q,l,K,G=(r_[*b"i==Q*&.1A7l]"]-35)/64;b,s,k=Z([-7*v,5*abs(o)-9*abs(v),fmax(v,X)-.5]);L=.8-.6*k
o+=.01*(C(W,-L,L)-o);v+=.001*C(4*(C(V,-.4,1.5-abs(W))-v),-1,.7+2*(v<.5))
E=.004*(33*(v*v+o*o)+9*X*X>s+.1);c=Z(c+E-.002);w=Z(w+E*(c>.6)-.002);p+=.03*(a+B*k+.4*b)*(w>0)
N=A-m*b;O=c*(f+.08*b);e=y+O;q=u*c-.05*k;D=K*k+.3*s+.1*b-l;S=Z((g*sin(p)+D)/(1+D));T=1-S;P=Z(v-.5)*Z(g*cos(p))*T;I=w*(n+Q*k+.2*s)*S
h=w*v*(j-.04*v)*g*cos(p+.8);R=.02*g*c+w*S*(.2*Y-x)-.1*T*x;F=.2*T*e
d.ctrl=r_[c_[(N-1)*q+.5*O-.4*s*I+h+F-w*S*e,R,.12*w*o*(1+s)*(S-.85*T),q+I-.5*P,-N*q-(G-.3*s)*I+.1*(P+C(X-C(V,-.4*b,9),-.3*(s+b),1))+F,-.7*R].flat,-.2*r_[-o,x,e],c_[.2-.6*h,.2*g,[[0,1.4,0,0,0]]*2].flat]
```

## Quickstart

```bash
pip install mujoco numpy glfw
python viewer.py    # Interactive arrow-key / WASD + Shift 3D GUI
python minimal.py   # Standalone 38s headless 10-stage verification loop
```

## How It Works

1. **Complex-Quaternion 360° Body Frame**: `U = q - 1j*z` projects world quaternion & planar velocity onto yaw-invariant body-frame `(roll, pitch, vx, vy)` in one complex product (`(U*r_[2*x+2j*y, d.qvel[:2]@[U,1j*U]]).view('d')`) without rotation matrices or inverse trig.
2. **Cross-Regime Symbolic Gait (`PySR` + CMA-ES)**: Symbolic distillation unifies quiet standing, double-support forward/backward walking, aerial running (`>40%` flight phase), sprinter-decoupled braking (`P(v)` vs `k(max(v, X))`), and asymmetric swing/stance hip-yaw turning into one branchless vector expression (`g = r_[1, -1]`) with 12 ASCII-quantized parameters `b"i==Q*&.1A7l]"`.

## Credits

- Follow-up to our earlier 103-byte dexterous hand trial ([revo3-heuristic-learning](https://github.com/DavidLXu/revo3-heuristic-learning)), originally inspired by [@Trinkle23897](https://github.com/Trinkle23897)'s Heuristic Learning and [@MilesCranmer](https://github.com/MilesCranmer)'s [PySR](https://github.com/MilesCranmer/PySR).
- Unitree G1 29-DoF MJCF model from [google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie) (BSD-3-Clause).
