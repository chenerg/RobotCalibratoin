"""Build G1's two fixed tip TCP transforms in the local gripper and flange frames."""
import json
import yaml
import numpy as np
from g1 import URDF, JOINTS, chain
from tcp_geometry import geometry


def build():
    shape = geometry()
    tip = shape['closed_tip_z_m']
    cameras = yaml.safe_load((URDF.parent/'G1_120s.yaml').read_text())['cameras']
    transforms = {}
    for side in ('l','r'):
        name = 'gripper_' + side
        base = name + '_base_link'
        flange = 'arm_' + side + '_end_link'
        def pin(part):
            j = JOINTS[name+'_'+part+'_link1']
            assert j.find('parent').get('link') == base
            return np.fromstring(j.find('origin').get('xyz'),sep=' ')
        z = np.array([0.,0.,1.])
        hand = 'left' if side=='l' else 'right'
        camera = cameras['hand_'+hand]
        if camera['mount'] != base:
            raise ValueError(f'Unexpected mount for {hand}')
        opening = pin('inner') - pin('outer')
        opening /= np.linalg.norm(opening)
        y = np.cross(z,opening)
        if not np.isclose(np.linalg.norm(y),1.) or tip <= 0:
            raise ValueError('Check finger direction and opening axis')
        # The nominal wrist mount determines the sign only. Verify every episode separately.
        lateral = y @ (np.asarray(camera['p']) - tip*z)
        if not np.isfinite(lateral) or abs(lateral)<1e-6:
            raise ValueError(f'Ambiguous camera side for {hand}')
        if lateral>0:
            y = -y
        x = np.cross(y,z)
        if not np.isclose(abs(x@opening),1.):
            raise ValueError('TCP X must follow opening')
        tcp = np.eye(4)
        tcp[:3,:3] = np.column_stack((x,y,z))
        tcp[2,3] = tip
        assert np.allclose(tcp[:3,:3].T@tcp[:3,:3],np.eye(3))
        assert np.isclose(np.linalg.det(tcp[:3,:3]),1)
        mount = chain(flange,base,{},1)[0]
        transforms['left_tcp' if side=='l' else 'right_tcp'] = {
            'wrist':'hand_'+hand, 'nominal_wrist_y_tcp_m':-abs(float(lateral)),
            'parent':base, 'flange':flange, 'T_gripper_base_tcp':tcp.tolist(),
            'T_flange_tcp':(mount@tcp).tolist()}
    return dict(mode='tip',definition='fixed_closed_fingertip_midpoint',
                offset_z_m=tip,units='m',convention='tcp-tip-v3',
                axes=dict(x='jaw opening (Y cross Z)',y='away from wrist camera',z='wrist to tips'),
                transforms=transforms,derived_from='G1_120s.urdf, G1_120s.yaml, gripper_link5.glb')


if __name__=='__main__':
    frame = build()
    (URDF.parent/'tcp_frame.json').write_text(json.dumps(frame,indent=2)+'\n')
    for key,value in frame['transforms'].items():
        print(key,np.array(value['T_flange_tcp']))
