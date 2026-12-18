"""Playbooks: a run as readable stages, each with a goal, checks and ranked ways to reach it. The engine checks every
stage, keeps a checkpoint after each good one, and on failure goes back to it and tries the next way."""
from .engine import Engine, DEFAULT_PLAYBOOKS, playbook_for  # noqa: F401
