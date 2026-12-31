"""Pack the link-local meshes and compute OmniPicker free-motion kinematics."""
import base64
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation

source = Path(__file__).resolve().parents[1]/'assets/g1/G1_omnipicker_visual.urdf'
root = ET.parse(source)
def key(name):
    return re.sub(r'^idx\d+_', '', name)
def xyz(e, field='xyz'):
    return np.fromstring(e.get(field), sep=' ')
joint = {}
for e in root.findall('joint'):
    name = key(e.get('name'))
    o = e.find('origin')
    rot = Rotation.from_euler('xyz', xyz(o,'rpy'))
    j = dict(name=name, type=e.get('type'), parent=e.find('parent').get('link'),
             child=e.find('child').get('link'), pose=[*xyz(o), *rot.as_quat()])
    if j['type'] != 'fixed':
        j['axis'] = xyz(e.find('axis')).tolist()
        j['bounds'] = [float(e.find('limit').get(k)) for k in ('lower','upper')]
    m = e.find('mimic')
    if m is not None:
        j['mimic'] = [key(m.get('joint')),float(m.get('multiplier')),float(m.get('offset'))]
    joint[name] = j

def mesh(name):
    path = root.find(f'link[@name="{name}"]/visual/geometry/mesh').get('filename')
    points = np.fromfile(source.parent/path, dtype='V12,(3,3)f4,V2', offset=84)['f1'].reshape(-1,3)
    return np.unique(points, axis=0, return_inverse=True)

def linkage(drives):
    """Joint 3 at rest during free travel. Solve joints 2 and 4 by circle intersection."""
    result = {}
    for loop in root.findall('loop_joint'):
        prefix = loop.find('link1').get('link').removesuffix('link2')
        def j(i): return joint[prefix+'joint'+str(i)]
        outer = prefix.replace('inner','outer')+'joint1'
        q = drives[:,0 if '_l_' in prefix else 1]
        sign = 1 if 'outer' in prefix else -1
        if sign==1: result[outer]=q
        else: assert j(1)['mimic']==[outer,-1.,0.]
        q1 = sign*q
        # Both pivot axes have the same orientation. In this plane the axes point along -Z.
        assert j(1)['pose'][3:]==j(2)['pose'][3:]
        assert all(j(i)['axis']==[0,0,-1] for i in (1,2,3,4))
        rot = Rotation.from_quat(j(1)['pose'][3:])
        offset = rot.inv().apply(np.subtract(j(2)['pose'][:3],j(1)['pose'][:3]))
        def xy(v): return complex(*v[:2])
        p2,p4 = [xy(xyz(loop.find(k))) for k in ('link1','link2')]
        tip = (xy(j(3)['pose'])+xy(j(4)['pose']))*np.exp(-1j*q1)
        delta = xy(offset)-tip
        cosine = (abs(delta)**2+abs(p4)**2-abs(p2)**2)/(2*abs(delta)*abs(p4))
        assert np.all(abs(cosine)<=1)
        pin = abs(p4)*np.exp(1j*(np.angle(delta)-sign*np.arccos(cosine)))
        q2 = -np.angle((pin-delta)/p2)
        q4 = -np.angle(pin/p4)-q1
        error = tip+p4*np.exp(-1j*(q1+q4))-xy(offset)-p2*np.exp(-1j*q2)
        assert np.max(np.hypot(abs(error),offset[2])) < 3e-5
        for i,value in ((1,q1),(2,q2),(4,q4)):
            a,b=j(i)['bounds']
            assert value.min()>=a and value.max()<=b
        result[j(2)['name']]=q2
        result[j(4)['name']]=q4
    assert len(result)==10
    return result


def clearance_table():
    # Extreme projections depend only on the convex hull of each link4 mesh.
    from scipy.spatial import ConvexHull
    qs = np.linspace(*joint['gripper_l_outer_joint1']['bounds'], 2049)
    values = linkage(np.column_stack([qs,qs]))
    gaps = {}
    for side in 'lr':
        gap = np.zeros_like(qs)
        for finger,sign in [('outer',1),('inner',-1)]:
            pre = f'gripper_{side}_{finger}_'
            p1,p3,p4 = [joint[pre+'joint'+str(i)]['pose'] for i in (1,3,4)]
            rot = Rotation.from_quat(p1[3:]).as_matrix()
            v,_ = mesh(pre+'link4')
            v = v[ConvexHull(v).vertices]
            q1 = sign*qs
            q4 = values[pre+'joint4']
            base = Rotation.from_euler('z',-q1[:,None]).apply(np.add(p3[:3],p4[:3]))@rot[1]+p1[1]
            axis = Rotation.from_euler('z',(q1+q4)[:,None]).apply(rot[1])
            gap += sign*base+(sign*axis@v.T).min(axis=1)
        assert gap[0]<0<gap[-1] and np.all(np.diff(gap)>0)
        gaps[side] = gap
        print(side, 'contact angle (deg)', np.degrees(np.interp(0,gap,qs)),
              'open clearance (mm)', 1000*gap[-1])
    return qs,gaps


def geometry():
    qs,gaps=clearance_table()
    frames={}
    for side,hand in [('l','left'),('r','right')]:
        q=float(np.interp(0,gaps[side],qs))
        values=linkage(np.array([[q,q]]))
        ztips=[]
        for finger,sign in [('outer',1),('inner',-1)]:
            prefix=f'gripper_{side}_{finger}_'
            T=np.eye(4)
            for n,angle in [(1,q*sign),(3,0),(4,values[prefix+'joint4'][0])]:
                j=joint[prefix+'joint'+str(n)]
                A=np.eye(4)
                A[:3,3]=j['pose'][:3]
                A[:3,:3]=(Rotation.from_quat(j['pose'][3:])*Rotation.from_rotvec(np.array(j['axis'])*angle)).as_matrix()
                T=T@A
            v=mesh(prefix+'link4')[0]@T[:3,:3].T+T[:3,3]
            ztips.append(float(v[:,2].max()))
        assert abs(ztips[0]-ztips[1])<.0001
        mount=joint['ee_'+side+'_joint']
        flange=np.eye(4)
        flange[:3,:3]=Rotation.from_quat(mount['pose'][3:]).as_matrix()
        flange[:3,3]=mount['pose'][:3]
        # Symmetric tip pair about the local Z axis. Head imagery places
        # both wrist cameras on the negative Y side of the arm flange.
        tcp=np.eye(4)
        tcp[2,3]=np.mean(ztips)
        local=np.linalg.inv(flange)@tcp
        assert abs(local[1,0])>.99999 and local[2,2]>.99999
        frames[hand+'_tcp']=dict(parent=mount['child'],flange=mount['parent'],
            T_gripper_base_tcp=local.tolist(),T_flange_tcp=tcp.tolist(),
            contact_rad=q,tip_z_m=ztips,wrist_side='negative flange Y')
    return dict(definition='fixed_closed_fingertip_midpoint',units='m',transforms=frames)

if __name__=='__main__':
    (source.parent/'tcp_frame.json').write_text(json.dumps(geometry(),indent=2)+'\n')
