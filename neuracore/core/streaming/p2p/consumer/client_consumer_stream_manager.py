"""Client streaming manager for real-time robot data streaming.

This module provides WebRTC-based peer-to-peer streaming capabilities for robot
sensor data including video feeds and JSON event streams. It handles signaling,
connection management, and automatic reconnection with exponential backoff.
"""

import asyncio
import logging
import time

from aiohttp import ClientSession
from neuracore_types import (
    AvailableRobotInstance,
    HandshakeMessage,
    MessageType,
    OpenConnectionDetails,
    SynchronizedPoint,
)

from neuracore.core.auth import Auth, get_auth
from neuracore.core.config.get_current_org import get_current_org
from neuracore.core.streaming.p2p.base_p2p_connection_manager import (
    BaseP2PStreamManager,
)
from neuracore.core.streaming.p2p.consumer.consumer_connection import (
    PeerToPeerConsumerConnection,
)
from neuracore.core.streaming.p2p.consumer.ice_models import IceConfig
from neuracore.core.streaming.p2p.consumer.sync_point_parser import merge_sync_points
from neuracore.core.streaming.p2p.enabled_manager import EnabledManager
from neuracore.core.streaming.p2p.provider.global_live_data_enabled import (
    get_consume_live_data_enabled_manager,
)
from neuracore.core.streaming.p2p.signalling_endpoint import (
    SignallingTarget,
    legacy_endpoint,
)

logger = logging.getLogger(__name__)

# A renegotiated link delivers again well inside a minute.
RETAINED_SAMPLE_KEEP_S = 60.0


class ClientConsumerStreamManager(BaseP2PStreamManager):
    """Manages WebRTC streaming connections for robot sensor data.

    Handles peer-to-peer connections, signaling, video tracks, and JSON data streams
    with automatic reconnection and proper cleanup.
    """

    def __init__(
        self,
        robot_id: str,
        robot_instance: int,
        local_stream_id: str,
        client_session: ClientSession,
        loop: asyncio.AbstractEventLoop,
        org_id: str | None = None,
        auth: Auth | None = None,
    ):
        """Initialize the client streaming manager.

        Args:
            robot_id: Unique identifier for the robot
            robot_instance: Instance number of the robot
            local_stream_id: Unique identifier of this recipient.
            client_session: HTTP client session for API requests
            loop: Event loop for async operations
            org_id: The unique identifier for the organization. If not provided,
                defaults to the current org.
            auth: Authentication object. If not provided, uses default auth
        """
        self.robot_id = robot_id
        self.robot_instance = robot_instance
        self.local_stream_id = local_stream_id
        self.loop = loop
        self.client_session = client_session
        self._current_track_information: AvailableRobotInstance | None = None
        self.org_id = org_id or get_current_org()
        self.auth = auth or get_auth()
        self.signalling = legacy_endpoint(self.org_id, self.auth)
        self.streaming = EnabledManager.derived_manger(
            get_consume_live_data_enabled_manager(), loop=loop
        )
        self.streaming.add_listener(EnabledManager.DISABLED, self._on_close)
        self.connections: dict[str, PeerToPeerConsumerConnection] = {}
        # Last samples per remote node. A replacement connection starts empty,
        # so this keeps data already received when a link is renegotiated.
        self._retained_data: dict[str, SynchronizedPoint] = {}
        self._retained_at: dict[str, float] = {}
        # Each signalling stream has its own TURN credentials.
        self.ice_configs: dict[str, IceConfig] = {}

    @property
    def enabled_manager(self) -> EnabledManager:
        """Get the enabled manager for this streaming manager.

        Returns:
            EnabledManager: determines wether this streaming manager is enabled
        """
        return self.streaming

    @property
    def current_track_information(self) -> AvailableRobotInstance | None:
        """Get the current track information for this robot instance.

        Returns:
            AvailableRobotInstance: The tracks that are currently provided by
                this robot instance.
        """
        return self._current_track_information

    @current_track_information.setter
    def current_track_information(
        self, current_track_information: AvailableRobotInstance | None
    ) -> None:
        """Set the current track information for this robot instance.

        Args:
            current_track_information: The tracks that are currently provided by
                this robot instance.
        """
        self._current_track_information = current_track_information
        if current_track_information is None:
            return

        for connection in self.connections.values():
            connection.expected_tracks = current_track_information.tracks.get(
                connection.remote_stream_id, []
            )

    async def _get_ice_config(self, target: SignallingTarget) -> IceConfig:
        """Get, once per signalling stream, the ICE configuration.

        Returns:
            IceConfig: The ICE configuration containing STUN/TURN server details.
        """
        ice_config = self.ice_configs.get(target.stream_id)
        if ice_config is not None:
            return ice_config

        base_url, headers = await target.endpoint()
        # The response is read within a context manager so the underlying
        # connection is released back to the session pool.
        async with self.client_session.get(
            f"{base_url}/turn_servers/{target.stream_id}",
            headers=headers,
        ) as response:
            ice_config = IceConfig.model_validate(await response.json())
        self.ice_configs[target.stream_id] = ice_config
        return ice_config

    def _remember(self, remote_stream_id: str, data: SynchronizedPoint) -> None:
        """Keep the latest samples from one remote node.

        Args:
            remote_stream_id: Remote node these samples came from.
            data: Samples to merge into the retained sync point. Keys absent
                from ``data`` are left as they were. An empty sync point is
                ignored, so a replacement that has not received anything yet
                cannot extend how long the saved samples are kept.
        """
        if not data.data:
            return
        previous = self._retained_data.get(remote_stream_id)
        self._retained_data[remote_stream_id] = (
            merge_sync_points(data)
            if previous is None
            else merge_sync_points(previous, data)
        )
        self._retained_at[remote_stream_id] = time.monotonic()

    def _drop_expired(self) -> None:
        """Drop samples a node has not refreshed within the keep window."""
        expired_before = time.monotonic() - RETAINED_SAMPLE_KEEP_S
        expired = [
            remote_stream_id
            for remote_stream_id, received_at in self._retained_at.items()
            if received_at <= expired_before
        ]
        for remote_stream_id in expired:
            self._retained_data.pop(remote_stream_id, None)
            del self._retained_at[remote_stream_id]

    def _detach(self, connection_id: str) -> None:
        """Drop a connection from the live map, keeping samples it received.

        Args:
            connection_id: Connection to drop.
        """
        connection = self.connections.pop(connection_id, None)
        if connection is None:
            return
        self._remember(connection.remote_stream_id, connection.get_latest_data())

    def get_latest_data(self) -> SynchronizedPoint:
        """Gets a sync point of the latest data from every remote node.

        Includes samples from connections that were replaced, until that
        node disconnects, sends a newer value for the same key, or sends
        nothing for ``RETAINED_SAMPLE_KEEP_S`` seconds.

        Returns:
            The latest data from all remote nodes.
        """
        self._drop_expired()
        for connection in self.connections.values():
            self._remember(connection.remote_stream_id, connection.get_latest_data())
        return merge_sync_points(*self._retained_data.values())

    def all_remote_nodes_connected(self) -> bool:
        """Get wether all the remote nodes are connected.

        Returns:
            True if all remote nodes are connected, False otherwise.
        """
        if self.current_track_information is None:
            return False

        connection_stream_map = {
            connection.remote_stream_id: connection
            for connection in self.connections.values()
        }

        return all(
            stream_id in connection_stream_map
            and connection_stream_map[stream_id].fully_connected()
            for stream_id in self.current_track_information.tracks.keys()
            if stream_id != self.local_stream_id
        )

    def num_remote_nodes(self) -> int:
        """Get the number of remote nodes that should be connected.

        Based on the current information of other nodes get the number of
        remote nodes that should be connected. for this robot.

        Returns:
            The number of remote nodes that should be connected.
        """
        if self.current_track_information is None:
            return 0

        return sum(
            1
            for stream_id in self.current_track_information.tracks.keys()
            if stream_id != self.local_stream_id
        )

    async def create_new_connection(
        self,
        remote_stream_id: str,
        connection_id: str,
        connection_details: OpenConnectionDetails,
        target: SignallingTarget | None = None,
    ) -> EnabledManager:
        """Create a new peer-to-peer connection to a remote stream.

        Args:
            remote_stream_id: ID of the remote stream to connect to
            connection_id: Unique identifier for this connection
            connection_details: The describes the type of connection to establish.
            target: The stream that signals the connection. Defaults to this
                manager's legacy stream.

        Returns:
            The enabled manager for this connection.
        """
        expected_tracks = []
        if self.current_track_information is not None:
            expected_tracks = self.current_track_information.tracks.get(
                remote_stream_id, []
            )

        target = target or SignallingTarget(self.local_stream_id, self.signalling)
        connection = PeerToPeerConsumerConnection(
            connection_id=connection_id,
            local_stream_id=target.stream_id,
            remote_stream_id=remote_stream_id,
            connection_details=connection_details,
            client_session=self.client_session,
            expected_tracks=expected_tracks,
            ice_config=await self._get_ice_config(target),
            org_id=self.org_id,
            loop=self.loop,
            auth=self.auth,
            signalling=target.endpoint,
        )

        @connection.enabled_manager.on(EnabledManager.DISABLED)
        def on_close() -> None:
            self._detach(connection_id)

        self.connections[connection_id] = connection

        return connection.enabled_manager

    async def remove_connection(self, connection_id: str) -> None:
        """Remove a peer-to-peer connection, keeping samples it already received.

        Args:
             connection_id: ID of the connection to end.
        """
        connection = self.connections.get(connection_id)
        self._detach(connection_id)
        if connection is not None:
            connection.close()

    async def forget_remote(self, remote_stream_id: str) -> None:
        """Drop a remote node and the samples retained for it.

        Args:
            remote_stream_id: Remote node that is no longer available.
        """
        self._retained_data.pop(remote_stream_id, None)
        self._retained_at.pop(remote_stream_id, None)
        for connection_id, connection in list(self.connections.items()):
            if connection.remote_stream_id != remote_stream_id:
                continue
            self.connections.pop(connection_id, None)
            connection.close()

    async def on_message(self, message: HandshakeMessage) -> None:
        """Handle a signalling message for one of the manager's connections.

        Args:
            message: The message to handle.
        """
        connection = self.connections.get(message.connection_id, None)
        if not connection:
            raise ValueError(f"Connection not found for id: {message.connection_id}")

        if message.type == MessageType.ICE_CANDIDATE:
            await connection.on_ice(message.data)
        elif message.type == MessageType.SDP_OFFER:
            await connection.on_offer(message.data)
        else:
            logger.warning(f"Unsupported message type: {message.type}")

    def _on_close(self) -> None:
        """Internal cleanup method called when streaming is disabled."""
        for connection in list(self.connections.values()):
            connection.close()

        self.connections.clear()
        self._retained_data.clear()
        self._retained_at.clear()
