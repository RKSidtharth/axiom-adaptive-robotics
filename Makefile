.PHONY: test doctor dashboard reproduce
test:
	python -m pytest -q
doctor:
	python -m axiom doctor
dashboard:
	python -m axiom dashboard
reproduce:
	set -e; for module in expert train evaluate ppo planning tasks push cell extensions replication baselines sequence visualize; do MUJOCO_GL=egl MPLBACKEND=Agg python -m axiom.$$module; done

.PHONY: studio-experiments
studio-experiments:
	set -e; for module in spatial refine audit sweep showcase; do MUJOCO_GL=egl python -m axiom.$$module; done
