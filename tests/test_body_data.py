import json
import torch
from md_pmg.data import Corpus, observation_indices


def test_body_pair_observations_keep_exact_capture_time_and_scene(tmp_path):
    # Wrong second-boundary indices or a 25/50Hz conversion error must fail.
    frames=64
    ticks=torch.arange(0,frames*2,5)
    depth=(ticks.float()*.02+.5)[:,None,None].expand(-1,40,40).half()
    scene=dict(planes=[],floor=0.,excluded=0,triangles=torch.empty(0,3,3),
               triangle_owners=torch.empty(0,dtype=torch.long))
    q=torch.zeros(frames,27)
    q[:,0]=torch.arange(frames)
    erp=tmp_path/'erp.pt'
    torch.save(dict(depth=depth,valid=torch.ones_like(depth,dtype=torch.bool),frame=ticks),erp)
    torch.save(dict(q=q,position=torch.zeros(frames,32,3),
        rotation=torch.eye(3).expand(frames,32,3,3),support_height=torch.zeros(frames,4),
        support_id=torch.zeros(frames,4,dtype=torch.long),scene=scene,
        erp_cache=str(erp),observation_index=observation_indices(ticks,frames)),tmp_path/'motion.pt')
    row=dict(id='a',path='motion.pt',split='train',frames=frames,
             variants=[dict(id='a',path='motion.pt')])
    (tmp_path/'manifest.json').write_text(json.dumps(dict(schema='md_pmg.positions.v3',
        coordinate_frame='z_up',records=[row])))
    corpus=Corpus(tmp_path,'cpu',progress=False,raycast=True)
    batch=corpus.sample(32,24,8,augment=False,next_history=12)
    start=batch['q'][:,0,0]
    for key,boundary in [('erp',8),('next_erp',12)]:
        expected_tick=((2*(start+boundary-1)-4)/5).floor()*5
        expected_depth=(expected_tick*.02+.5).half().float()/8
        torch.testing.assert_close(batch[key][:,0,0,0],expected_depth)
    expected_time=(((2*(start+11)-4)/5).floor()*5)/2-start
    torch.testing.assert_close(batch['next_capture_time'],expected_time)
    assert len(corpus.ray_scenes)==1
    assert corpus.ray_scenes[0]['triangle_owners'].numel()==0
    assert batch['scene_id'].eq(0).all()
