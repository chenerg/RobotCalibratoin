"""Recover the two pad contact surfaces from G1 visuals and solve the four-bar linkage."""
import json
import struct
import numpy as np
from scipy.optimize import brentq
from g1 import URDF, chain

def contact_surface():
    buf = (URDF.parent/'gripper_link5.glb').read_bytes()
    end = 20 + struct.unpack_from('<I',buf,12)[0]
    doc = json.loads(buf[20:end])
    # This G1 pad has one mesh, with an identity visual and node transform.
    assert len(doc['nodes']) == 1 and set(doc['nodes'][0]) == {'mesh','name'}
    def data(index):
        a = doc['accessors'][index]
        view = doc['bufferViews'][a['bufferView']]
        start = end + 8 + view.get('byteOffset',0) + a.get('byteOffset',0)
        return np.frombuffer(buf, {5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']],
                             count=a['count']*(3 if a['type']=='VEC3' else 1),offset=start)
    prim = doc['meshes'][0]['primitives'][0]
    vertices = data(prim['attributes']['POSITION']).astype(float).reshape(-1,3)
    tri = vertices[data(prim['indices']).reshape(-1,3)]
    # Both pad meshes use local -X for the flat surface facing the opposing jaw.
    surface = tri[np.all(abs(tri[:,:,0]-vertices[:,0].min())<1e-7,axis=1)]
    area = np.linalg.norm(np.cross(surface[:,1]-surface[:,0],surface[:,2]-surface[:,0]),axis=1)/2
    assert 0.0008 < area.sum() < 0.00092
    return vertices, np.average(surface.mean(1),axis=0,weights=area), float(area.sum())

def pads(side,q):
    # G1_120s.yaml closed loop between links 2 and 4, expressed in the finger plane.
    q=np.atleast_1d(q)
    A=.032553+.10644j+(.01946+.0129j)*np.exp(-1j*q)
    B=.017+.122j+(-.00932+.05635j)*np.exp(-1j*q*1.0285714285714287)
    u,v=-.02888+.04341j,-.01546+.0156j
    q4=np.arccos((abs(B-A)**2-abs(u)**2-abs(v)**2)/(2*abs(u*v)))+np.angle(u/v)
    q3=np.angle((B-A)/(u+v*np.exp(1j*q4)))+q
    assert np.max(abs(A+np.exp(1j*(q3-q))*(u+v*np.exp(1j*q4))-B)) < 1e-9
    g=f'gripper_{side}_'
    matrices=[]
    for part in ('inner','outer'):
        j=g+part+'_joint'
        values={j+'1':q,j+'3':q3,j+'4':q4}
        matrices.append(chain(g+'base_link',g+part+'_link5',values,len(q)))
    return np.array(matrices)

def geometry():
    vertices,centroid,area=contact_surface()
    def gap(q):
        T=pads('l',q)[:,0]
        x=vertices@T[:,0,:3].T+T[:,0,3]
        return x[:,0].min()-x[:,1].max()
    q0=brentq(gap,0,0.1)
    angles=np.r_[q0,np.linspace(0,1,1001)]
    T=pads('l',angles)
    assert np.allclose(T,pads('r',angles),atol=1e-10)
    mid=(T@np.r_[centroid,1]).mean(0)[:,:3]
    assert abs(mid[:,:2]).max()<1e-7
    tip=float(np.max(vertices@T[0,0,2,:3]+T[0,0,2,3]))
    return dict(contact_centroid_link5_m=centroid.tolist(),contact_area_mm2=area*1e6,
                first_contact_rad=q0,closed_pad_midpoint_z_m=float(mid[0,2]),
                closed_tip_z_m=tip,open_pad_midpoint_z_m=float(mid[-1,2]),
                pad_midpoint_range_m=[float(mid[1:,2].min()),float(mid[1:,2].max())])

if __name__=='__main__':
    print(json.dumps(geometry(),indent=2))
