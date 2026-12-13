import json
import numpy as np
import pytest

torch=pytest.importorskip('torch')
from taklatoon.env import TaklaToonEnv
from taklatoon.config import PhysicsParams
from taklatoon.models.dynamics import DynamicsModel
from taklatoon.models.ensemble import Ensemble, train_ensemble
from taklatoon.models.analytical import AnalyticalModel
from taklatoon.planning.mpc import MPC, PlannerConfig, project
from taklatoon.training.adaptation import Adapter
from taklatoon.training.offline import TrainingConfig
from taklatoon.recording import TransitionRecorder
from taklatoon.evaluation.runner import Budget, tasks, run_task


@pytest.fixture(autouse=True)
def threads():
    old=torch.get_num_threads(); torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def test_projection_preserves_geometry_and_latch():
    env=TaklaToonEnv(level='gap'); obs,_=env.reset(seed=1); env.close()
    x=torch.tensor(obs).expand(2,1,-1).clone(); y=x.clone(); y[...,1]-=.1
    p=project(x,y,torch.tensor([0]))
    assert torch.all(p[...,4]==1)
    assert torch.allclose(x[...,1],p[...,1])
    assert torch.allclose(x[...,5:7]+x[...,:2],p[...,5:7]+p[...,:2])
    assert torch.count_nonzero(p[...,17:])==0


@pytest.mark.parametrize('method',['shooting','cem'])
def test_planner_actions_reproducible_without_simulator(monkeypatch,method):
    env=TaklaToonEnv(); obs,_=env.reset(seed=1); env.close()
    def fail(*a,**kw): raise AssertionError('imagined simulator call')
    monkeypatch.setattr(TaklaToonEnv,'step',fail)
    monkeypatch.setattr(TaklaToonEnv,'reset',fail)
    c=PlannerConfig(12,16,method)
    p=MPC(AnalyticalModel(),c,12); q=MPC(AnalyticalModel(),c,12)
    assert p.select(obs,True)==q.select(obs,True)
    assert p.previous.min()>=0 and p.previous.max()<6
    assert p.last_paths.shape==(2,12,2)
    assert np.isfinite(p.last_paths).all()


def test_ensemble_checkpoint_and_independent_adaptation(tmp_path):
    m=Ensemble([DynamicsModel(8),DynamicsModel(8)])
    m.save(tmp_path/'m.pt',{})
    loaded=Ensemble.load(tmp_path/'m.pt')
    env=TaklaToonEnv(); x,_=env.reset(seed=2); y,*_=env.step(2); env.close()
    o=torch.tensor(x).expand(2,1,-1); a=torch.tensor([2]); old=m.predict(o,a).detach()
    torch.testing.assert_close(loaded.predict(o,a),old)
    assert loaded.members[0].network[0].weight.data_ptr()!=loaded.members[1].network[0].weight.data_ptr()
    adapter=Adapter(loaded,2,interval=1,gradient_steps=2)
    assert adapter.observe(x,2,y)
    assert not torch.equal(loaded.predict(o,a),old)
    torch.testing.assert_close(Ensemble.load(tmp_path/'m.pt').predict(o,a),old)


def test_bootstrap_training_and_rollout_diagnostics(tmp_path):
    env=TransitionRecorder(TaklaToonEnv(level='motion',max_steps=20),tmp_path/'data')
    try:
        for i in range(4):
            env.reset(seed=i)
            for _ in range(20): env.step(2)
    finally: env.close()
    (tmp_path/'data'/'evaluator.jsonl').unlink()
    report=train_ensemble([tmp_path/'data'],tmp_path/'model',TrainingConfig(epochs=2,hidden_size=8,rollout_horizon=4),2)
    assert report['rollout']['windows']>0
    split=json.loads((tmp_path/'model'/'split.json').read_text())
    for boot in report['bootstrap_episodes']:
        assert set(boot)<=set(split['training_episodes'])
    assert np.isfinite(report['validation_motion_mse'])


def test_budget_and_replayable_agent_log(tmp_path):
    model=Ensemble([DynamicsModel(8),DynamicsModel(8)])
    checkpoint=tmp_path/'m.pt'; model.save(checkpoint,{})
    task=tasks(['gap'],1,1,layout='alternate')[0]
    result=run_task(checkpoint,task,'random',tmp_path/'run',Budget(7,3,2,1),PlannerConfig(4,8))
    rows=[json.loads(x) for x in (tmp_path/'run'/'predictions.jsonl').read_text().splitlines()]
    assert result['interactions']==len(rows)==7
    assert [r['phase'] for r in rows]==['probe']*3+['solve']*4
    assert sum(r['updated'] for r in rows)==3
    assert all(np.isfinite(r['motion_mse']) for r in rows)
    from taklatoon.training.data import load_runs
    assert len(load_runs([tmp_path/'run']).actions)==7


def test_analytical_fits_from_airborne_observations():
    model=AnalyticalModel(); env=TaklaToonEnv(physics_override=PhysicsParams(1300,570,3))
    x,_=env.reset(seed=2)
    try:
        for i in range(12):
            a=3 if i==0 else 0
            y,*_=env.step(a); model.observe(x,a,y); x=y
        assert abs(model.gravity-1300)<.1
        assert abs(model.jump-570)<15
    finally: env.close()
