"""Interactive MuJoCo viewer for the 816-byte Unitree G1 controller.
Controls (when glfw is installed):
  Arrow Keys / WASD : Walk forward, reverse, turn left/right
  Shift + Up / W    : Aerial sprint
  M                 : Toggle continuous auto-tour
  R                 : Reset to origin
"""
import time
from pathlib import Path
import mujoco
from numpy import*

LAW = """C=clip;Z=lambda x:C(x,0,1);g=r_[1,-1];q,x,y,z=d.qpos[3:7];U=q-1j*z;x,y,X,Y=(U*r_[2*x+2j*y,d.qvel[:2]@[U,1j*U]]).view('d')
a,B,u,A,m,f,j,n,Q,l,K,G=(r_[*b"i==Q*&.1A7l]"]-35)/64;b,s,k=Z([-7*v,5*abs(o)-9*abs(v),fmax(v,X)-.5]);L=.8-.6*k
o+=.01*(C(W,-L,L)-o);v+=.001*C(4*(C(V,-.4,1.5-abs(W))-v),-1,.7+2*(v<.5))
E=.004*(33*(v*v+o*o)+9*X*X>s+.1);c=Z(c+E-.002);w=Z(w+E*(c>.6)-.002);p+=.03*(a+B*k+.4*b)*(w>0)
N=A-m*b;O=c*(f+.08*b);e=y+O;q=u*c-.05*k;D=K*k+.3*s+.1*b-l;S=Z((g*sin(p)+D)/(1+D));T=1-S;P=Z(v-.5)*Z(g*cos(p))*T;I=w*(n+Q*k+.2*s)*S
h=w*v*(j-.04*v)*g*cos(p+.8);R=.02*g*c+w*S*(.2*Y-x)-.1*T*x;F=.2*T*e
d.ctrl=r_[c_[(N-1)*q+.5*O-.4*s*I+h+F-w*S*e,R,.12*w*o*(1+s)*(S-.85*T),q+I-.5*P,-N*q-(G-.3*s)*I+.1*(P+C(X-C(V,-.4*b,9),-.3*(s+b),1))+F,-.7*R].flat,-.2*r_[-o,x,e],c_[.2-.6*h,.2*g,[[0,1.4,0,0,0]]*2].flat]"""

M = mujoco.MjModel.from_xml_path(str(Path(__file__).with_name("g1_scene.xml")))
d = mujoco.MjData(M)
ns = {"d": d, "p": 0.0, "c": 0.0, "w": 0.0, "v": 0.0, "o": 0.0, "V": 0.0, "W": 0.0, "X": 0.0}
exec("from numpy import*", ns)
comp = compile(LAW, "<816b>", "exec")


def tour_vw(t: float):
    t = t % 38.5
    return (0,0) if t<1.2 else (.52,0) if t<4.5 else (1.55,0) if t<9 else (0,0) if t<12 else (.45,.68) if t<18.2 else (1.55,0) if t<22.4 else (0,0) if t<26 else (-.38,0) if t<29.8 else (0,0) if t<30.8 else (0,.78) if t<33.6 else (0,-.78) if t<36.4 else (0,0)


try:
    import glfw
    if not glfw.init():
        raise RuntimeError
    win = glfw.create_window(1200, 760, "Unitree G1 — 816-Byte Controller (Arrows/WASD + Shift | M: Auto | R: Reset)", None, None)
    if not win:
        glfw.terminate()
        raise RuntimeError
    glfw.make_context_current(win)
    glfw.swap_interval(1)

    cam, opt, pert = mujoco.MjvCamera(), mujoco.MjvOption(), mujoco.MjvPerturb()
    mujoco.mjv_defaultCamera(cam); mujoco.mjv_defaultOption(opt); mujoco.mjv_defaultPerturb(pert)
    cam.distance, cam.elevation, cam.azimuth = 3.0, -17.0, 138.0
    scn = mujoco.MjvScene(M, maxgeom=2000)
    ctx = mujoco.MjrContext(M, mujoco.mjtFontScale.mjFONTSCALE_150)
    st = {"auto": False, "t0": 0.0, "walk_t": 0.0, "drag": False, "mx": 0.0, "my": 0.0}

    def reset():
        mujoco.mj_resetData(M, d)
        for k in ("p", "c", "w", "v", "o", "V", "W", "X"):
            ns[k] = 0.0
        st["t0"], st["walk_t"] = float(d.time), 0.0

    def on_key(w, key, sc, act, mods):
        if act != glfw.PRESS:
            return
        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(w, True)
        elif key == glfw.KEY_M:
            st["auto"], st["t0"] = not st["auto"], float(d.time)
        elif key == glfw.KEY_R:
            reset()

    glfw.set_key_callback(win, on_key)
    glfw.set_mouse_button_callback(win, lambda w, b, a, m: st.update(drag=(glfw.get_mouse_button(w, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS), mx=glfw.get_cursor_pos(w)[0], my=glfw.get_cursor_pos(w)[1]))
    glfw.set_cursor_pos_callback(win, lambda w, x, y: (setattr(cam, "azimuth", cam.azimuth - 0.35 * (x - st["mx"])), setattr(cam, "elevation", float(clip(cam.elevation - 0.25 * (y - st["my"]), -75, -4))), st.update(mx=x, my=y)) if st["drag"] else st.update(mx=x, my=y))
    glfw.set_scroll_callback(win, lambda w, xo, yo: setattr(cam, "distance", float(clip(cam.distance * (0.9 ** yo), 1.4, 9.0))))

    last = time.perf_counter()
    while not glfw.window_should_close(win):
        now = time.perf_counter()
        dt_wall = min(0.05, max(0.001, now - last)); last = now
        up = glfw.get_key(win, glfw.KEY_UP) == glfw.PRESS or glfw.get_key(win, glfw.KEY_W) == glfw.PRESS
        dn = glfw.get_key(win, glfw.KEY_DOWN) == glfw.PRESS or glfw.get_key(win, glfw.KEY_S) == glfw.PRESS
        lf = glfw.get_key(win, glfw.KEY_LEFT) == glfw.PRESS or glfw.get_key(win, glfw.KEY_A) == glfw.PRESS
        rt = glfw.get_key(win, glfw.KEY_RIGHT) == glfw.PRESS or glfw.get_key(win, glfw.KEY_D) == glfw.PRESS
        sh = glfw.get_key(win, glfw.KEY_LEFT_SHIFT) == glfw.PRESS or glfw.get_key(win, glfw.KEY_RIGHT_SHIFT) == glfw.PRESS
        if up or dn or lf or rt:
            st["auto"] = False

        for _ in range(max(1, int(round(dt_wall / M.opt.timestep)))):
            if st["auto"]:
                V, W = tour_vw(float(d.time) - st["t0"])
            else:
                X, vv, ww = float(ns["X"]), float(ns["v"]), float(ns["w"])
                st["walk_t"] = (st["walk_t"] + 0.002) if (ww > 0.95 and vv > 0.2) else (0.0 if vv <= 0.05 else st["walk_t"])
                dr = (1 if lf else 0) - (1 if rt else 0)
                jb = 0.42 if X > 0.52 else 0.0
                if up and not dn:
                    V, W = (0, 0) if (vv < -0.02 or X < -0.08) else ((0.42, 0.0) if X > 0.65 else (0.44, 0.48 * dr)) if dr else ((0.52 if st["walk_t"] < 1.8 else (0.55 if X > 1.25 else 1.28)), 0.0) if sh else (0.45 if X > 0.70 else 0.52, 0.0)
                elif dn and not up:
                    V, W = (jb, 0.0) if (vv > 0.01 or X > 0.05 or (vv >= 0 and ww > 0.02)) else (-0.38, 0.35 * dr)
                elif dr:
                    V, W = (jb, 0.0) if (abs(X) > 0.15 or abs(vv) > 0.03) else (0.0, 0.76 * dr)
                else:
                    V, W = jb, 0.0
            ns["V"], ns["W"] = float(V), float(W)
            exec(comp, ns)
            mujoco.mj_step(M, d)
            if d.qpos[2] < 0.46:
                reset()
                break

        cam.lookat[:] = [d.qpos[0], d.qpos[1], 0.75]
        fw, fh = glfw.get_framebuffer_size(win)
        vp = mujoco.MjrRect(0, 0, fw, fh)
        mujoco.mjv_updateScene(M, d, opt, pert, cam, mujoco.mjtCatBit.mjCAT_ALL, scn)
        mujoco.mjr_render(vp, scn, ctx)
        glfw.swap_buffers(win)
        glfw.poll_events()
    glfw.terminate()
except Exception:
    import mujoco.viewer
    def _cb(m, data):
        ns["V"], ns["W"] = tour_vw(float(data.time))
        exec(comp, ns)
    mujoco.set_mjcb_control(_cb)
    mujoco.viewer.launch(M, d)
