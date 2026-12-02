"""Reuse keyboard ownership/playback while encoding only displayed past poses."""
import math
import time

import torch

from motionbricks_rx.locomotion.planner import MotionFrames
from motionbricks_rx.locomotion.runtime import LocomotionRuntime


class SmartRuntime(LocomotionRuntime):
    def __init__(self, generator, options, *, executor=None):
        super().__init__(generator, options, executor=executor)
        self.history = generator.initial_motion().copy()
        self.history_stamp = None

    def receive(self, client_id, message, now=None):
        with self.lock:
            super().receive(client_id, message, now)
            if message.get('type') == 'reset':
                self.history = self.generator.initial_motion().copy()
                self.history_stamp = now

    def _remember(self, motion, now):
        count = self.generator.history_frames
        self.history = MotionFrames(
            torch.cat((self.history.root, motion.root))[-count:].clone(),
            torch.cat((self.history.body, motion.body))[-count:].clone())
        self.history_stamp = now

    def _remember_hold(self, now):
        if self.history_stamp is None:
            self.history_stamp = now
        ticks = int((now-self.history_stamp)*self.generator.fps+1e-7)
        count = min(self.generator.history_frames, ticks)
        if count > 0:
            self._remember(MotionFrames(self.buffer.root[:1].repeat(count, 1),
                                        self.buffer.body[:1].repeat(count, 1)),
                           self.history_stamp+ticks/self.generator.fps)

    def tick(self, now=None):
        now = time.monotonic() if now is None else now
        with self.lock:
            if self.closed:
                return
            if self.owner is not None and now-self.last_seen > self.options['heartbeat_timeout']:
                self._freeze(now)
                self.owner = None
            self._expire_input(now)
            self._collect(now)
            elapsed = min(max(now-self.last_tick, 0.), .1)
            self.last_tick = now
            if self.paused:
                self._remember_hold(now)
                self.next_frame = now+1/self.generator.fps
                return
            turning = (self.axes[2] if self.input_mode == 'analog' else
                       int('ArrowLeft' in self.keys)-int('ArrowRight' in self.keys))
            angle = self.heading+turning*self.options['turn_rate']*elapsed
            self.heading = math.atan2(math.sin(angle), math.cos(angle))
            command = self._command()
            stationary = not turning and not (command.speed and (command.forward or command.left))
            if not stationary:
                self.idle_ready = False
            due = max(0, int((now-self.next_frame)*self.generator.fps+1+1e-7))
            steps = min(due, 2, len(self.buffer)-1)
            if steps:
                self._remember(self.buffer.slice(1, steps+1), now)
                self.buffer = self.buffer.slice(steps).copy()
                self.played_abs += steps
                self.next_frame += steps/self.generator.fps
            else:
                self._remember_hold(now)
            if len(self.buffer) == 1 or due > 2:
                self.next_frame = now+1/self.generator.fps
            needs_motion = not (stationary and self.idle_ready)
            if (needs_motion and self.future is None and
                    (len(self.buffer) <= self.context_frames or
                     self.played_abs-self.last_submit >= self.options['replan_frames'])):
                self.job = (self.epoch, self.revision, self.played_abs, stationary)
                self.last_submit = self.played_abs
                self.future = self.executor.submit(
                    self.generator.generate, self.history.copy(), command,
                    frames=self.generation_frames, scan_mode=self.scan_mode)

    def snapshot(self):
        result = super().snapshot()
        result.update(history_frames=self.generator.history_frames,
                      history_source='played poses only; no tracker feedback',
                      model_step=getattr(self.generator, 'step', None))
        return result
