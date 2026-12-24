# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0


"""Public parameter contracts on real native writes, getters and cache invalidation."""

from pathlib import Path

import pytest
import torch

from motrix_env_core.base import EnvCfg
from motrix_env_core.config.scene.base import SceneCfg
from motrix_env_core.config.sim import SimCfg
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.events import EventManager, FuncEventCfg
from motrix_env_core.manager.metrics import MetricsManager
from motrix_env_core.manager.random import RandomSource
from motrix_env_core.manager.reset import ResetManager
from motrix_env_core.manager.resolver import (
    ManagerTermResolver,
    ResolvedResetProgram,
    ResolvedSimReset,
    SimResetTermCall,
)
from motrix_env_core.mdp.randomization import (
    randomize_contact_impedance,
    randomize_link_inertia,
    randomize_parameter,
)
from motrix_env_core.sim import model, read, write
from motrix_env_core.sim.model import SimModelDeclaration
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.selection.geom import GeomSelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import LinkSelector
from motrix_env_motrixsim.runtime import MotrixSimBackend

pytestmark = pytest.mark.integration


@pytest.fixture
def backend(tmp_path: Path) -> MotrixSimBackend:
    path = tmp_path / "parameters.xml"
    path.write_text("""<mujoco><worldbody>
      <body name="first"><joint name="hinge" armature="0.1" damping="0.2" frictionloss="0.3"/>
        <geom name="g1" type="sphere" size="0.1" mass="2" solref="0.02 1"/>
        <body name="second" pos="0 0 0.3">
          <joint name="ball" type="ball" armature="0.4" damping="0.5" frictionloss="0.6"/>
          <geom name="g2" type="sphere" size="0.1" mass="3" solref="0.03 0.8"/>
        </body>
      </body></worldbody><actuator>
        <motor name="bounded" joint="hinge" forcerange="-10 20"/>
        <motor name="unbounded" joint="hinge"/>
      </actuator></mujoco>""")
    return MotrixSimBackend(SceneCfg(file=path), SimCfg(gravity=(0, 0, 0)), 3)


CASES = [
    ("JointArmature", "joints", ("ball", "hinge"), [0.8, 0.7]),
    ("JointDamping", "joints", ("ball", "hinge"), [0.9, 0.8]),
    ("JointFrictionLoss", "joints", ("ball", "hinge"), [0.7, 0.6]),
    ("ActuatorForceRange", "actuators", ("unbounded", "bounded"), [[-3, 5], [-4, 6]]),
    ("LinkInertia", "links", ("second", "first"), [[0.3, 0.4, 0.5, 0.01, 0.02, 0.03], [0.2, 0.25, 0.3, 0, 0.01, 0]]),
    ("GeomContactResponse", "geoms", ("g2", "g1"), [[0.05, 0.7], [0.04, 0.9]]),
    ("GeomContactImpedance", "geoms", ("g2", "g1"), [[0.7, 0.9, 0.01, 0.4, 3], [0.6, 0.8, 0.02, 0.5, 2]]),
]


@pytest.mark.parametrize("name,field,targets,value", CASES)
def test_nominal_effective_write_order_and_partial_cache(backend, name, field, targets, value) -> None:
    nominal_query = (
        model.ActuatorForceRangeQuery(selection=ActuatorSelector(entity=None, names=targets))
        if name == "ActuatorForceRange"
        else getattr(model, name + "Query")(
            selection={"joints": JointSelector, "links": LinkSelector, "geoms": GeomSelector}[field](
                entity=None, names=targets
            )
        )
    )
    selection = {"joints": JointSelector, "actuators": ActuatorSelector, "links": LinkSelector, "geoms": GeomSelector}[
        field
    ](entity=None, names=targets)
    effective_query = getattr(read, name + "Query")(selection=selection)
    declaration = getattr(write, name + "Write")(selection=selection)
    assert isinstance(declaration, write.ParameterOverrideWrite)
    assert isinstance(effective_query, read.OverrideParameterQuery)
    nominal = nominal_query.resolve(backend.compile_model([nominal_query]), context="nominal parameter")
    reads = backend.compile_reads({"parameter": effective_query, "alias": effective_query})
    second_reader = backend.compile_reads({"parameter": effective_query})
    reads.execute()
    second_reader.execute()
    initial = reads["parameter"].clone()
    torch.testing.assert_close(initial, nominal.unsqueeze(0).expand_as(initial))
    assert reads["parameter"] is reads["alias"]
    program = backend.compile_writes({"parameter": declaration})
    expected = torch.tensor(value, dtype=torch.float32).unsqueeze(0).expand_as(initial)
    assert program.buffer("parameter").shape == initial.shape
    program.buffer("parameter").copy_(expected)
    program.execute(torch.tensor([2, 0]))
    # Readers refresh independently and only selected dirty rows are exposed.
    reads.execute(torch.tensor([2]))
    torch.testing.assert_close(reads["parameter"][2], expected[2])
    torch.testing.assert_close(reads["parameter"][:2], initial[:2])
    reads.execute()
    second_reader.execute()
    torch.testing.assert_close(reads["parameter"][[0, 2]], expected[[0, 2]])
    torch.testing.assert_close(reads["parameter"][1], initial[1])
    torch.testing.assert_close(second_reader["parameter"], reads["parameter"])
    # Nominal metadata must not accidentally use the mutated runtime data.
    torch.testing.assert_close(
        nominal_query.resolve(backend.compile_model([nominal_query]), context="nominal parameter"), nominal
    )
    # A rejected request must not become a cached effective value.
    program.buffer("parameter").fill_(float("nan"))
    program.execute()
    before = reads["parameter"].clone()
    reads.execute()
    torch.testing.assert_close(reads["parameter"], before)
    backend.compile_writes({}, reset=True).execute(torch.tensor([0]))
    reads.execute()
    torch.testing.assert_close(reads["parameter"][0], initial[0])
    torch.testing.assert_close(reads["parameter"][2], expected[2])


@pytest.mark.parametrize("name,field,targets,value", CASES)
@pytest.mark.parametrize("selection", [(), ("missing",), ("missing", "missing")])
def test_parameter_target_validation(backend, name, field, targets, value, selection) -> None:
    selector = {"joints": JointSelector, "actuators": ActuatorSelector, "links": LinkSelector, "geoms": GeomSelector}[
        field
    ](entity=None, names=selection)
    with pytest.raises((ValueError, KeyError)):
        backend.compile_writes({"p": getattr(write, name + "Write")(selection=selector)})
    with pytest.raises((ValueError, KeyError)):
        backend.compile_reads({"p": getattr(read, name + "Query")(selection=selector)})
    with pytest.raises((ValueError, KeyError)):
        query = (
            model.ActuatorForceRangeQuery(selection=ActuatorSelector(entity=None, names=selection))
            if name == "ActuatorForceRange"
            else getattr(model, name + "Query")(
                selection={"joints": JointSelector, "links": LinkSelector, "geoms": GeomSelector}[field](
                    entity=None, names=selection
                )
            )
        )
        backend.compile_model([query])


def test_inertia_write_preserves_mass_and_current_com(backend) -> None:
    reads = backend.compile_reads(
        {
            "mass": read.LinkMassQuery(selection=LinkSelector(entity=None, names=("first",))),
            "com": read.LinkCenterOfMassQuery(selection=LinkSelector(entity=None, names=("first",))),
            "inertia": read.LinkInertiaQuery(selection=LinkSelector(entity=None, names=("first",))),
        }
    )
    com = backend.compile_writes({"com": write.LinkComWrite(selection=LinkSelector(entity=None, names=("first",)))})
    com.buffer("com").copy_(torch.tensor([0.1, 0.2, 0.3]))
    com.execute()
    reads.execute()
    mass, center = reads["mass"].clone(), reads["com"].clone()
    inertia = backend.compile_writes(
        {"inertia": write.LinkInertiaWrite(selection=LinkSelector(entity=None, names=("first",)))}
    )
    tensor = torch.tensor([0.3, 0.4, 0.5, 0.01, 0.02, 0.03])
    inertia.buffer("inertia").copy_(tensor)
    inertia.execute()
    reads.execute()
    torch.testing.assert_close(reads["inertia"], tensor.expand(3, 1, 6))
    # Invalid principal moments must not independently replace the current axes.
    inertia.buffer("inertia")[1, 0] = torch.tensor([0.1, 0.2, 0.5, 0.0, 0.0, 0.0])
    inertia.execute(torch.tensor([1]))
    reads.execute()
    torch.testing.assert_close(reads["inertia"], tensor.expand(3, 1, 6))
    torch.testing.assert_close(reads["mass"], mass)
    torch.testing.assert_close(reads["com"], center)


def test_randomization_terms_execute_through_selected_reset_manager(backend: MotrixSimBackend) -> None:
    # Keep the generic scene (including a ball joint), not a complete task fixture.
    joints, links, geoms = ("ball", "hinge"), ("second", "first"), ("g2", "g1")
    nominal_queries = {
        "armature": model.JointArmatureQuery(selection=JointSelector(entity=None, names=joints)),
        "damping": model.JointDampingQuery(selection=JointSelector(entity=None, names=joints)),
        "friction": model.JointFrictionLossQuery(selection=JointSelector(entity=None, names=joints)),
        "force": model.ActuatorForceRangeQuery(selection=ActuatorSelector(entity=None, names=("bounded",))),
        "inertia": model.LinkInertiaQuery(selection=LinkSelector(entity=None, names=links)),
        "response": model.GeomContactResponseQuery(selection=GeomSelector(entity=None, names=geoms)),
        "impedance": model.GeomContactImpedanceQuery(selection=GeomSelector(entity=None, names=geoms)),
    }
    metadata = backend.compile_model(nominal_queries.values())
    nominal = {name: query.resolve(metadata, context=name) for name, query in nominal_queries.items()}
    reads = backend.compile_reads(
        {
            "armature": read.JointArmatureQuery(selection=JointSelector(entity=None, names=joints)),
            "damping": read.JointDampingQuery(selection=JointSelector(entity=None, names=joints)),
            "friction": read.JointFrictionLossQuery(selection=JointSelector(entity=None, names=joints)),
            "force": read.ActuatorForceRangeQuery(selection=ActuatorSelector(entity=None, names=("bounded",))),
            "inertia": read.LinkInertiaQuery(selection=LinkSelector(entity=None, names=links)),
            "response": read.GeomContactResponseQuery(selection=GeomSelector(entity=None, names=geoms)),
            "impedance": read.GeomContactImpedanceQuery(selection=GeomSelector(entity=None, names=geoms)),
        }
    )
    ctx = ManagerContext(
        env_id=torch.arange(3),
        actions={},
        commands={},
        metrics={},
        dt=0.02,
        sim_reset_requested=torch.zeros(3, dtype=torch.bool),
        terminated=torch.zeros(3, dtype=torch.bool),
        truncated=torch.zeros(3, dtype=torch.bool),
        sim_failed=torch.zeros(3, dtype=torch.bool),
        episode_steps=torch.zeros(3, dtype=torch.int64),
        common_steps=torch.zeros((), dtype=torch.int64),
        max_episode_steps=0,
        reward=torch.zeros(3),
        rand=RandomSource(),
    )

    def reset_manager(scale: float) -> ResetManager:
        impedance = nominal["impedance"][0]
        configs = {
            "armature": FuncEventCfg(
                mode="sim_reset",
                func=randomize_parameter,
                params={
                    "output": write.JointArmatureWrite(selection=JointSelector(entity=None, names=joints)),
                    "nominal": nominal_queries["armature"],
                    "ranges": (scale, scale),
                },
            ),
            "damping": FuncEventCfg(
                mode="sim_reset",
                func=randomize_parameter,
                params={
                    "output": write.JointDampingWrite(selection=JointSelector(entity=None, names=joints)),
                    "nominal": nominal_queries["damping"],
                    "ranges": (scale, scale),
                },
            ),
            "friction": FuncEventCfg(
                mode="sim_reset",
                func=randomize_parameter,
                params={
                    "output": write.JointFrictionLossWrite(selection=JointSelector(entity=None, names=joints)),
                    "nominal": nominal_queries["friction"],
                    "ranges": (scale, scale),
                },
            ),
            "force": FuncEventCfg(
                mode="sim_reset",
                func=randomize_parameter,
                params={
                    "output": write.ActuatorForceRangeWrite(
                        selection=ActuatorSelector(entity=None, names=("bounded",))
                    ),
                    "nominal": nominal_queries["force"],
                    "ranges": (scale, scale),
                },
            ),
            "inertia": FuncEventCfg(
                mode="sim_reset",
                func=randomize_link_inertia,
                params={
                    "output": write.LinkInertiaWrite(selection=LinkSelector(entity=None, names=links)),
                    "nominal": nominal_queries["inertia"],
                    "log_range": (0.0, 0.0),
                    "shear_range": (0.0, 0.0),
                },
            ),
            "response": FuncEventCfg(
                mode="sim_reset",
                func=randomize_parameter,
                params={
                    "output": write.GeomContactResponseWrite(selection=GeomSelector(entity=None, names=geoms)),
                    "nominal": nominal_queries["response"],
                    "ranges": (scale, scale),
                },
            ),
            "impedance": FuncEventCfg(
                mode="sim_reset",
                func=randomize_contact_impedance,
                params={
                    "output": write.GeomContactImpedanceWrite(selection=GeomSelector(entity=None, names=geoms)),
                    "lower": impedance,
                    "upper": impedance,
                },
            ),
        }
        declarations = [
            value
            for config in configs.values()
            for value in config.params.values()
            if isinstance(value, SimModelDeclaration)
        ]
        queries = {
            str(index): query
            for index, query in enumerate(
                declaration for declaration in declarations if isinstance(declaration, model.ModelQuery)
            )
        }
        metadata = backend.compile_model(queries.values())
        build = BuildContext(cfg=EnvCfg(), actions={}, commands={}, model=metadata, num_envs=3, seed=7)
        events = EventManager(configs, build)
        sim_model_params = {
            declaration: declaration.resolve(metadata, context="parameter reset") for declaration in declarations
        }
        events.bind_calls({}, sim_model_params, sim=backend)
        terms = events.sim_reset_terms()
        resolver = ManagerTermResolver(sim_model_params=sim_model_params)
        resolved = []
        output_offset = 0
        for name, term in terms.items():
            call = SimResetTermCall(
                function=term.dispatch,
                args=tuple(resolver._resolve_term_arg(arg) for arg in term.args),
                kwargs={
                    key: resolver._resolve_term_arg(value, path=f"params[{key!r}]")
                    for key, value in term.kwargs.items()
                },
            )
            resolved.append(ResolvedSimReset(call, f"sim_reset_{name}_writes", output_offset, len(term.writes)))
            output_offset += len(term.writes)
        program = ResolvedResetProgram(
            context=ctx,
            sim_states={},
            command_updates=(),
            episode_reset_calls=(),
            command_reset_hooks=(),
            sim_reset_terms=tuple(resolved),
        )
        return ResetManager(
            terms, backend, program, compile=False, reset_metrics=MetricsManager(program.context.env_id.numel()).reset
        )

    initial = reset_manager(1.5)
    initial.reset_sim(torch.arange(3), torch.ones(3, dtype=torch.bool))
    reads.execute()
    before = {key: reads[key].clone() for key in reads.keys}
    for key in ("armature", "damping", "friction", "force", "response"):
        torch.testing.assert_close(before[key], (nominal[key] * 1.5).unsqueeze(0).expand_as(before[key]))
    torch.testing.assert_close(before["inertia"], nominal["inertia"].unsqueeze(0).expand_as(before["inertia"]))

    selected = reset_manager(0.75)
    ids = torch.tensor([2, 0])
    # Both episode and sim-only reset must randomize selected rows, without
    # changing the other world's overrides or compounding the previous scale.
    for episode_reset in (torch.ones(2, dtype=torch.bool), torch.zeros(2, dtype=torch.bool)):
        selected.reset_sim(ids, episode_reset)
        reads.execute()
        for key in reads.keys:
            torch.testing.assert_close(reads[key][1], before[key][1])
        for key in ("armature", "damping", "friction", "force", "response"):
            expected = (nominal[key] * 0.75).unsqueeze(0).expand_as(reads[key][ids])
            torch.testing.assert_close(reads[key][ids], expected)
        for key in ("inertia", "impedance"):
            torch.testing.assert_close(reads[key][ids], nominal[key].unsqueeze(0).expand_as(reads[key][ids]))
