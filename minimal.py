import mujoco
from numpy import*

M = mujoco.MjModel.from_xml_path("g1_scene.xml")
d = mujoco.MjData(M)
p = c = w = v = o = 0

for _ in range(19000):
    t = d.time
    V, W = (0,0) if t<1.2 else (.52,0) if t<4.5 else (1.55,0) if t<9 else (0,0) if t<12 else (.45,.68) if t<18.2 else (1.55,0) if t<22.4 else (0,0) if t<26 else (-.38,0) if t<29.8 else (0,0) if t<30.8 else (0,.78) if t<33.6 else (0,-.78) if t<36.4 else (0,0)
    C=clip;Z=lambda x:C(x,0,1);g=r_[1,-1];q,x,y,z=d.qpos[3:7];U=q-1j*z;x,y,X,Y=(U*r_[2*x+2j*y,d.qvel[:2]@[U,1j*U]]).view('d')
    a,B,u,A,m,f,j,n,Q,l,K,G=(r_[*b"i==Q*&.1A7l]"]-35)/64;b,s,k=Z([-7*v,5*abs(o)-9*abs(v),fmax(v,X)-.5]);L=.8-.6*k
    o+=.01*(C(W,-L,L)-o);v+=.001*C(4*(C(V,-.4,1.5-abs(W))-v),-1,.7+2*(v<.5))
    E=.004*(33*(v*v+o*o)+9*X*X>s+.1);c=Z(c+E-.002);w=Z(w+E*(c>.6)-.002);p+=.03*(a+B*k+.4*b)*(w>0)
    N=A-m*b;O=c*(f+.08*b);e=y+O;q=u*c-.05*k;D=K*k+.3*s+.1*b-l;S=Z((g*sin(p)+D)/(1+D));T=1-S;P=Z(v-.5)*Z(g*cos(p))*T;I=w*(n+Q*k+.2*s)*S
    h=w*v*(j-.04*v)*g*cos(p+.8);R=.02*g*c+w*S*(.2*Y-x)-.1*T*x;F=.2*T*e
    d.ctrl=r_[c_[(N-1)*q+.5*O-.4*s*I+h+F-w*S*e,R,.12*w*o*(1+s)*(S-.85*T),q+I-.5*P,-N*q-(G-.3*s)*I+.1*(P+C(X-C(V,-.4*b,9),-.3*(s+b),1))+F,-.7*R].flat,-.2*r_[-o,x,e],c_[.2-.6*h,.2*g,[[0,1.4,0,0,0]]*2].flat]
    mujoco.mj_step(M, d)
