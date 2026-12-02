"""Viser replay: joint angles directly drive URDF; evaluated tensors stay fixed."""

import argparse
from pathlib import Path

import numpy as np
import viser
from viser.extras import ViserUrdf

from motionbricks_rx.viewer import ComparisonViewer, ViewerOptions
from motionbricks_rx.viewer_io import load_bundles


class RootBodyViewer(ComparisonViewer):
    def __init__(self, server, bundle, options):
        self._robots, self._roots, self._joint_indices = {}, {}, {}
        super().__init__(server, bundle, options)

    def _load_mesh_cache(self):
        pass  # Persistent ViserUrdf actors own the rendered robot geometry.

    def _build_controls(self):
        super()._build_controls()
        self.category_control = self.server.gui.add_dropdown('地形分类', ('全部', '平地', '楼梯'))
        self.category_control.on_update(self._gui_callback(lambda _: self._refresh_case_choices()))
        self.input_info = self.server.gui.add_markdown('')
        self.erp_image = self.server.gui.add_image(np.zeros((40, 40, 3), np.uint8), label='ERP深度：近暖远冷，黑色无观测')

    def _matching_cases(self):
        cases = super()._matching_cases()
        category = self.category_control.value if hasattr(self, 'category_control') else '全部'
        if category != '全部':
            kind = 'stair' if category == '楼梯' else 'flat'
            cases = tuple(case for case in cases if case.metadata.get('terrain') == kind)
        return cases

    def _add_actor(self, actor, color):
        if actor not in self._robots:
            # Outside /viewer: base scene rebuilds must not reload robot meshes.
            path = f'/pmg_actors/{actor}'
            self._roots[actor] = self.server.scene.add_frame(path, show_axes=False)
            robot = ViserUrdf(self.server, self.urdf, root_node_name=path,
                              mesh_color_override=tuple(c/255 for c in color)+(.8,))
            self._robots[actor] = robot
            self._joint_indices[actor] = np.asarray([self.bundle.joint_names.index(name)
                                                    for name in robot.get_actuated_joint_limits()])
        self._label_handles[actor] = self.server.scene.add_label(f'/viewer/{actor}/label', '真值' if actor == 'gt' else '模型')
        self.mesh_status = '27个关节角直接驱动URDF'

    def _update_actor(self, actor, index, positions, quaternions, offset, auxiliary_hidden):
        root, label = self._roots[actor], self._label_handles[actor]
        root.visible = label.visible = index is not None and not auxiliary_hidden
        if index is not None:
            root.position = positions[index, 0]+offset
            root.wxyz = quaternions[index, 0]
            self._robots[actor].update_cfg(self.case.arrays[f'{actor}_q'][index, self._joint_indices[actor]])
            label.position = root.position+np.array((0., 0., .35))

    def _offsets(self):
        if self.layout_control.value == 'overlay':
            return np.zeros(3), np.zeros(3)
        triangles = self.case.arrays['terrain_triangles']
        width = float(np.ptp(triangles[..., 1])) if triangles.size else 1.
        gap = max(1.4, width+.5)
        return np.array((0., -gap/2, 0.)), np.array((0., gap/2, 0.))

    def _rebuild_scene(self):
        with self._state_lock:
            super()._rebuild_scene()
            triangles = self.case.arrays['terrain_triangles']
            if triangles.size:
                faces = np.arange(len(triangles)*3).reshape(-1, 3)
                for actor, offset in zip(('gt', 'pred'), self._offsets()):
                    if actor == 'pred' and self.layout_control.value == 'overlay':
                        continue
                    self.server.scene.add_mesh_simple(f'/viewer/terrain/{actor}',
                        triangles.reshape(-1, 3)+offset, faces, color=(158, 171, 184), opacity=.85, side='double')
            h = self.case.metadata['history_frames']
            g = self.case.metadata['generation_frames']
            title = {'root': 'Root轨迹：机器人辅助姿态默认隐藏',
                     'pose': 'Body生成：使用真实Root路径',
                     'pipeline': '完整链路：使用模型Root路径'}[self.case.stage]
            self.input_info.content = (
                f'### {title}\n\n蓝色是真值，红色是模型。\n\n'
                f'前{h}帧为真实历史，随后{g}帧为未来（{g/self.case.fps:.2f}秒）。'
                '\n\nRoot单次预测；4/10步仅指Body去噪次数。'
                ('\n\n输入：真实历史、历史末端ERP、未来首尾各4帧的Root位置与heading（含高度）。'
                 if self.case.metadata.get('start_anchor', 'legacy_first_and_last') == 'legacy_first_and_last'
                 else '\n\n输入：真实历史（末4帧为起始约束）、历史末端ERP、未来末4帧Root目标（含高度）；未来首4帧不回填真值。')
                + ('此视图额外提供完整真实Root路径。' if self.case.stage == 'pose' else '')
                + ('辅助机器人使用真值关节角，可在高级诊断中显示。' if self.case.stage == 'root' else '')
                + '\n\n指标仅统计未来；关节角直接驱动机器人。')
            image = self.case.arrays['erp_depth']
            valid = self.case.arrays['erp_valid']
            scale = np.clip(image/8, 0, 1)
            rgb = np.stack((1-scale, .25+.5*(1-np.abs(2*scale-1)), scale), -1)
            self.erp_image.image = np.where(valid[..., None], rgb*255, 0).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bundle', type=Path, action='append', required=True)
    parser.add_argument('--urdf', type=Path, required=True)
    parser.add_argument('--port', type=int, default=9003)
    args = parser.parse_args()
    bundle = load_bundles(args.bundle)
    preferred = next((c.id for c in bundle.cases if c.stage == 'pipeline'
                      and 'walking_slow' in Path(c.source).name.lower()
                      and '4步' in c.scenario), None)
    options = ViewerOptions(bundles=tuple(args.bundle), host='127.0.0.1', port=args.port,
                            urdf=args.urdf, stage='pipeline', case=preferred,
                            layout='overlay', constraints=False)
    server = viser.ViserServer(host=options.host, port=options.port, label='md-pmg · Root / Body 评测')
    server.scene.set_up_direction('+z')
    viewer = RootBodyViewer(server, bundle, options)

    @server.on_client_connect
    def connected(client):
        client.camera.position = (3.5, -4., 2.2)
        client.camera.look_at = (0., 0., .8)
        client.camera.up_direction = (0., 0., 1.)

    print(f'Ready: http://127.0.0.1:{args.port} · {len(bundle.cases)} cases', flush=True)
    viewer.run_forever()


if __name__ == '__main__':
    main()
