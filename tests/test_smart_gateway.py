def test_gateway_can_match_installed_viser_without_changing_legacy_default():
    from motionbricks_rx.locomotion.web import WebGateway
    legacy = WebGateway(None, 0, host='127.0.0.1', port=0)
    current = WebGateway(None, 0, host='127.0.0.1', port=0,
                         scene_protocol='viser-v1.1.1')
    assert legacy.scene_protocol == 'viser-v1.1.0'
    assert current.scene_protocol == 'viser-v1.1.1'
    legacy._http_executor.shutdown()
    current._http_executor.shutdown()
