# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from hydra.core.config_search_path import ConfigSearchPath
from hydra.core.config_store import ConfigStore
from hydra.plugins.search_path_plugin import SearchPathPlugin
from motrix_deploy_piper.config.runtime import PiperRuntimeConfig


class MotrixDeployPiperSchemaPlugin(SearchPathPlugin):
    def manipulate_search_path(self, search_path: ConfigSearchPath) -> None:
        if any(
            entry.provider == "main" and entry.path == "pkg://motrix_deploy.config" for entry in search_path.get_path()
        ):
            ConfigStore.instance().store(group="runtime", name="_piper_schema", node=PiperRuntimeConfig)
            search_path.append(provider="motrix-deploy-piper", path="pkg://motrix_deploy_piper.config")
