"""EclipseRL: a GPU-native Rocket League simulator with a PPO learner that never leaves the GPU."""
from .sim import Sim, State, StateExt, Mutators, SimConfig
from .starts import SITUATIONS, Situation, Starts
from .env import Env, DefaultObs, ExtObs, DefaultReward, LookupTableAction
from .modes_rl import (
    ModeObs, ModeEnv, ModePreset, make_mode_preset,
    DropshotReward, HoopsReward, RumbleReward, HeatseekerReward, SnowdayReward,
)
from .fused_v3 import FusedExtObs, ConfigurableReward, RewardWeights, has_v3_kernels
from .actions import MultiDiscreteAction, ContinuousAction, RumbleAction
from .fp8 import FP8Linear, convert_to_fp8, fp8_supported
from .replay_starts import ReplayStartPool
from .recurrent import FrameStackObs, GRUActorCritic
from .search import BatchedLookaheadSearch, SearchResult
from .eval_harness import EvalHarness, compute_bradley_terry_elo
from .ppo import PPO, PPOConfig
from .learner_v32 import (
    AutoTuner, AutoTunerConfig, GNSMonitor, HLGaussCritic, PopArtValueNorm, symlog, symexp,
)
from .curriculum import (
    CurriculumStage, StageCondition, CurriculumScheduler, make_default_curriculum,
)
from .distill import DistillConfig, PolicyDistiller, distill_kl_loss
from .analytics import (
    SkillAnalyzer, SkillRadarReport, HighlightDetector, CheckpointDiff, compare_checkpoints,
)
from .league import LeagueManager, LeagueConfig, LeaguePlayer, LeagueRole
from .bc import ReplayDataset, BCConfig, BehavioralCloning, BCAnchor, bc_kl_loss
from .replay_import import export_start_pool, export_bc_dataset
from .optim import MuonWithAuxAdam
from .opponents import OpponentPool, elo, play
from .distributed import Distributed, init_distributed
from .log import TrainLog
from .rlbot_export import export_rlbot
from .onnx_export import export_rlbot_onnx
from .tune import find_sims

__version__ = "3.2.0"
