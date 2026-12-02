"""Local-only keyboard/velocity UI over the existing MotionBricks gateway."""
import argparse
import asyncio
from contextlib import redirect_stdout
import io
import logging
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import viser
from viser.extras import ViserUrdf
import yaml

from motionbricks_rx.locomotion.web import (
    WebGateway, _STATIC, _response, _run, configure_logging, reserve_public_socket,
)
from .features import rotation_6d_to_matrix
from .smart_runtime import SmartRuntime


def segments(points):
    points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    if len(points) == 1:
        points = np.repeat(points, 2, axis=0)
    return np.stack((points[:-1], points[1:]), axis=1)


class SmartGateway(WebGateway):
    def __init__(self, *args, title, **kwargs):
        super().__init__(*args, **kwargs)
        self.page = (_STATIC/'index.html').read_text().replace(
            'MotionBricks Smart Locomotion', 'md-pmg Smart Locomotion').replace(
            'MOTIONBRICKS · RX-P2', title).replace(
            '保留5帧上下文，重规划间隔最多为生成长度减5帧。',
            '输入8帧已播放历史，未来末4帧是目标条件；重规划间隔最多为生成长度减4帧。').replace(
            '高度扫描模式', 'ERP观测模式').replace(
            '切换后暂停并清除旧预测，请手动继续。部分遮挡／关闭仅支持带 mask 的 Root 和 Pose，旧模型仅支持完整扫描。',
            '使用实时ERP射线扫描，保持训练时的相机外参。当前仅开启完整观测。').replace(
            '“关闭”仅关闭高度扫描，不是关闭地图条件；目标高度、首尾条件和地形几何保持不变。',
            '目标高度由地图支撑面＋站立净高计算，并非模型无条件推断。').encode()

    async def _process_request(self, connection, request):
        if request.path == '/' and request.headers.get('Upgrade', '').lower() != 'websocket':
            return _response(200, self.page, 'text/html; charset=utf-8')
        return await super()._process_request(connection, request)


class SmartScene:
    def __init__(self, server, generator):
        self.server, self.generator = server, generator
        self.follow, self.last_generation = True, -1
        self.root = server.scene.add_frame('/pmg/robot', show_axes=False)
        self.robot = ViserUrdf(server, Path(generator.urdf), root_node_name='/pmg/robot')
        self.indices = np.asarray([generator.joint_names.index(name)
                                   for name in self.robot.get_actuated_joint_limits()])
        server.scene.add_grid('/pmg/ground', plane='xy', width=20, height=20,
                              cell_size=.25, section_size=1.)
        triangles = np.asarray(generator.scene['triangles'], dtype=np.float32)
        if triangles.size:
            server.scene.add_mesh_simple('/pmg/terrain', triangles.reshape(-1, 3),
                np.arange(len(triangles)*3).reshape(-1, 3),
                color=(158, 171, 184), side='double')
        zero = np.zeros((1, 2, 3), dtype=np.float32)
        self.path = server.scene.add_line_segments('/pmg/prediction', zero, (60, 220, 135), thickness=.015)
        self.goal = server.scene.add_line_segments('/pmg/goal', zero, (255, 177, 70), thickness=.02)
        self.info = server.gui.add_markdown(
            f'### md-pmg · Body {generator.step:,} / Root 100,000\n'
            '生成演示，未接物理跟踪器。绿色：预测Root，橙色：当前末端目标。\n'
            f'{generator.history_frames}帧已播放历史；每次按首帧XYZ／yaw归零后推理。\n'
            '训练覆盖28／52／80／96帧；其它长度作为插值测试使用。\n'
            '地图仅用于ERP扫描和目标高度查询。没有读取未来参考动作。')
        self.status = server.gui.add_markdown('等待领取控制权。')
        server.on_client_connect(lambda _: self._camera())

    def set_follow(self, value):
        self.follow = bool(value)

    def _camera(self):
        position = np.asarray(self.root.position)
        for client in self.server.get_clients().values():
            client.camera.position = position+np.array((2., -3., 1.7))
            client.camera.look_at = position+np.array((0., 0., .2))
            client.camera.up_direction = (0., 0., 1.)

    def update(self, frame, snapshot):
        with self.server.atomic():
            self.root.position = frame.root[0, :3].numpy()
            matrix = rotation_6d_to_matrix(frame.body[0, -6:]).numpy()
            quat = Rotation.from_matrix(matrix).as_quat()
            self.root.wxyz = quat[[3, 0, 1, 2]]
            self.robot.update_cfg(frame.body[0, 1:28].numpy()[self.indices])
            if snapshot['generations'] != self.last_generation:
                self.last_generation = snapshot['generations']
                if snapshot.get('root_path'):
                    self.path.points = segments(snapshot['root_path'])
                    self.goal.points = segments(snapshot['target_path'])
                metrics = snapshot['metrics']
                self.status.content = (
                    f'已生成{snapshot["generations"]}段；最近推理'
                    f'{metrics.get("generation_s", 0)*1000:.0f} ms。\n'
                    '控制入口与速度设置位于三维场景下方。')
        if self.follow:
            self._camera()

    def close(self):
        pass  # ViserServer owns the persistent robot and scene handles.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--scene', choices=('flat', 'pbfm'), default='pbfm')
    parser.add_argument('--checkpoint', type=Path)
    args = parser.parse_args()
    options = yaml.safe_load(args.config.read_text())
    if args.checkpoint is not None:
        options['checkpoint'] = str(args.checkpoint.resolve())
    options['scene_clip'] = options['scenes'][args.scene]
    if options['host'] != '127.0.0.1':
        raise ValueError('This unauthenticated model demo binds only 127.0.0.1')
    socket = reserve_public_socket(options['host'], options['port'])
    server = runtime = gateway = None
    log_directory, handler = configure_logging(options['log_dir'])
    try:
        from .smart_locomotion import SmartGenerator
        generator = SmartGenerator(options)
        with redirect_stdout(io.StringIO()):
            server = viser.ViserServer(host='127.0.0.1', port=0, verbose=False,
                                       label='md-pmg Smart Locomotion')
        server.scene.set_up_direction('+z')
        scene = SmartScene(server, generator)
        runtime = SmartRuntime(generator, options)
        gateway = SmartGateway(runtime, server.get_port(),
            host=options['host'], port=options['port'], sock=socket,
            title=f'MD-PMG · {args.scene.upper()} · BODY {generator.step}',
            set_follow=scene.set_follow, scene_protocol=f'viser-v{viser.__version__}')
        socket = None
        scene.update(runtime.current_frame(), runtime.snapshot())
        print(f'Ready: http://127.0.0.1:{options["port"]} · log {log_directory}', flush=True)
        asyncio.run(_run(runtime, scene, gateway, generator.fps))
    except KeyboardInterrupt:
        pass
    finally:
        if gateway is not None:
            asyncio.run(gateway.close())
        if runtime is not None:
            runtime.close()
        if server is not None:
            server.stop()
        if socket is not None:
            socket.close()
        logging.getLogger('motionbricks_rx.locomotion').removeHandler(handler)
        handler.close()


if __name__ == '__main__':
    main()
