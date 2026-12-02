"""Local Viser replay of GT, raw Root and conditioned Root in one scene."""

import argparse
import json
from pathlib import Path
import threading
import time

import numpy as np
import viser
from viser.extras import ViserUrdf


COLORS = {'target': (65, 145, 245), 'raw': (245, 144, 55), 'actual': (40, 205, 140)}
LABELS = {'target': '真值（蓝）', 'raw': '原始预测（橙）', 'actual': '回填后（绿）'}


class RootPathViewer:
    def __init__(self, server, bundle, urdf):
        self.server, self.bundle = server, Path(bundle)
        self.index = json.loads((self.bundle/'index.json').read_text())
        self.cases = self.index['cases']
        self.lock = threading.RLock()
        self.handles = {}
        self.rows = {}
        self.data = None
        condition_note = (
            '黄色点为旧合同未来首尾各4帧已知条件，包含高度。'
            if self.index.get('start_anchor') == 'legacy_first_and_last' else
            '起始锚点为历史末4帧；黄色点仅为未来末4帧goal，包含高度。'
        )
        self.server.gui.add_markdown(
            f'## Root {self.index["step"]//1000}k · 三路径对照\n\n'
            '🔵 真值　🟠 原始预测　🟢 回填后\n\n'
            f'{condition_note}\n\n'
            '**仅Root评测。辅助机器人使用真值关节角，不是Body生成结果。**')
        self.category = server.gui.add_dropdown('样例类别', ('全部', '平地', '上楼梯'))
        self.case_control = server.gui.add_dropdown('测试样例', tuple(c['label'] for c in self.cases))
        self.play = server.gui.add_checkbox('播放', False)
        self.frame = server.gui.add_slider('未来帧', min=0, max=self.index['generation_frames']-1, step=1, initial_value=0)
        self.speed = server.gui.add_slider('播放倍速', min=.25, max=2., step=.25, initial_value=1.)
        self.visibility = {key: server.gui.add_checkbox(label, True) for key, label in LABELS.items()}
        self.show_robot = server.gui.add_checkbox('辅助机器人（真值关节角＋回填Root）', True)
        self.show_constraints = server.gui.add_checkbox('已知条件点', True)
        self.reset = server.gui.add_button('重置视角')
        self.info = server.gui.add_markdown('')
        self.instant = server.gui.add_markdown('')
        self.robot_root = server.scene.add_frame('/auxiliary_robot', show_axes=False)
        self.robot = ViserUrdf(server, urdf, root_node_name='/auxiliary_robot',
                              mesh_color_override=(.68, .75, .85, .7))
        self.joint_indices = np.array([self.index['joint_names'].index(name)
                                      for name in self.robot.get_actuated_joint_limits()])
        self.category.on_update(lambda _: self.filter_cases())
        self.case_control.on_update(lambda _: self.load_case())
        self.frame.on_update(lambda _: self.render_frame())
        for control in (*self.visibility.values(), self.show_robot, self.show_constraints):
            control.on_update(lambda _: self.render_frame())
        self.reset.on_click(lambda _: self.reset_cameras())
        server.scene.add_grid('/floor', width=12, height=12, plane='xy', cell_size=.25)
        self.load_case()

    def filter_cases(self):
        kind = {'平地': 'flat', '上楼梯': 'stair'}.get(self.category.value)
        with self.lock:
            self.case_control.options = tuple(c['label'] for c in self.cases if kind is None or c['terrain'] == kind)
            if self.case_control.value not in self.case_control.options:
                self.case_control.value = self.case_control.options[0]
            self.load_case()

    def load_case(self):
        with self.lock, self.server.atomic():
            self.play.value = False
            self.case = next(c for c in self.cases if c['label'] == self.case_control.value)
            with np.load(self.bundle/self.case['file']) as saved:
                self.data = {k: saved[k].copy() for k in saved.files}
            self.server.scene.remove_by_name('/case')
            self.server.scene.add_frame('/case', show_axes=False)
            triangles = self.data['terrain_triangles']
            if triangles.size:
                self.server.scene.add_mesh_simple('/case/terrain', triangles.reshape(-1, 3),
                    np.arange(triangles.size//3).reshape(-1, 3), color=(160, 173, 185),
                    opacity=.85, side='double')
            history = self.data['history'][:, :3]
            self.server.scene.add_line_segments('/case/history', np.stack((history[:-1], history[1:]), 1),
                                                 (155, 160, 175), thickness=.005)
            for key, color in COLORS.items():
                points = self.data[key][:, :3]
                self.handles[key] = self.server.scene.add_line_segments('/case/'+key,
                    np.stack((points[:-1], points[1:]), 1), color, thickness=.005)
                self.rows[key] = (
                    self.server.scene.add_point_cloud('/case/'+key+'_cursor', points[:1], color,
                                                     point_size=.025, point_shape='circle', precision='float32'),
                    self.server.scene.add_line_segments('/case/'+key+'_heading', np.zeros((1, 2, 3)), color, thickness=.008))
            self.constraint_handle = self.server.scene.add_point_cloud('/case/conditions',
                self.data['target'][self.data['known'], :3], (250, 215, 70), point_size=.035,
                point_shape='diamond', precision='float32')
            m = self.case['metrics']
            self.info.content = (
                f'**{self.category_name()}** · 起始原始帧 {self.case["start_frame"]}\n\n'
                f'{self.index["history_frames"]}帧真实历史 → '
                f'{self.index["generation_frames"]}帧未来'
                f'（{self.index["fps"]}Hz）。窗口Root高度变化：'
                f'{self.case["rise_m"]:.3f} m。\n\n'
                f'自由区间位置RMSE：**{m["actual/free_position_rmse_m"]*1000:.1f} mm**\n\n'
                f'朝向MAE：{np.rad2deg(m["actual/heading_mae_rad"]):.2f}°；'
                f'加速度RMS：{m["actual/acceleration_rms_m_s2"]:.2f} / 真值 '
                f'{m["reference/acceleration_rms_m_s2"]:.2f} m/s²。\n\n'
                '位置RMSE按xyz分量计算。各路径显示同一时间区间，不做平滑。')
            self.frame.value = 0
            self.render_frame()
            self.reset_cameras()

    def category_name(self):
        return '上楼梯' if self.case['terrain'] == 'stair' else '平地'

    def render_frame(self):
        with self.lock, self.server.atomic():
            if self.data is None:
                return
            i = int(self.frame.value)
            for key in COLORS:
                visible = self.visibility[key].value
                self.handles[key].visible = visible
                cursor, arrow = self.rows[key]
                cursor.visible = arrow.visible = visible
                root = self.data[key][i]
                cursor.points = root[None, :3]
                angle = np.arctan2(root[4], root[3])
                end = root[:3]+.15*np.array((np.cos(angle), np.sin(angle), 0.))
                arrow.points = np.stack((root[:3], end))[None]
            self.constraint_handle.visible = self.show_constraints.value
            self.robot_root.visible = self.show_robot.value
            self.robot_root.position = self.data['actual'][i, :3]
            self.robot_root.wxyz = self.data['auxiliary_wxyz'][i]
            self.robot.update_cfg(self.data['q'][i, self.joint_indices])
            gt = self.data['target'][i, :3]
            raw_error = np.linalg.norm(self.data['raw'][i, :3]-gt)*1000
            actual_error = np.linalg.norm(self.data['actual'][i, :3]-gt)*1000
            status = '已知条件帧' if self.data['known'][i] else '自由生成帧'
            self.instant.content = (f'未来帧 **{i}** · {(i+1)/self.index["fps"]:.2f}秒 · **{status}**\n\n'
                f'当前三维位置距离误差：原始 {raw_error:.1f} mm；回填后 {actual_error:.1f} mm。')

    def reset_cameras(self):
        if self.data is None:
            return
        center = self.data['target'][:, :3].mean(0)
        for client in self.server.get_clients().values():
            client.camera.look_at = center
            client.camera.position = center+np.array((2.5, -3., 1.8))
            client.camera.up_direction = (0., 0., 1.)

    def run(self):
        previous = time.monotonic()
        while True:
            now = time.monotonic()
            if self.play.value and now-previous >= 1/(self.index['fps']*self.speed.value):
                with self.lock:
                    self.frame.value = (int(self.frame.value)+1) % self.index['generation_frames']
                previous = now
            elif not self.play.value:
                previous = now
            time.sleep(.005)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--urdf', type=Path, required=True)
    parser.add_argument('--port', type=int, default=9003)
    args = parser.parse_args()
    server = viser.ViserServer(host='127.0.0.1', port=args.port, label='md-pmg · Root 50k')
    server.scene.set_up_direction('+z')
    viewer = RootPathViewer(server, args.bundle, args.urdf)

    @server.on_client_connect
    def connected(client):
        viewer.reset_cameras()

    print(f'Ready: http://127.0.0.1:{args.port} · Root {viewer.index["step"]} · {len(viewer.cases)} cases', flush=True)
    viewer.run()


if __name__ == '__main__':
    main()
