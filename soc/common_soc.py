#!/usr/bin/env python3
# Copyright 2021 The CFU-Playground Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse
import importlib
import pkgutil
import os
from board_specific_workflows import workflow_factory, parse_workflow_args
from litex.soc.integration import soc
from litex_boards import targets
from typing import Callable


def load_bitstream_file(target, filename, variant=None, toolchain=None):
    """Program an existing file using only the board platform, without a SoC."""
    filename = os.path.abspath(filename)
    if not os.path.isfile(filename):
        raise FileNotFoundError(filename)
    platform_module = importlib.import_module(f'litex_boards.platforms.{target}')
    kwargs = {}
    if variant is not None:
        kwargs['variant'] = variant
    if toolchain is not None:
        kwargs['toolchain'] = toolchain
    platform = platform_module.Platform(**kwargs)
    platform.create_programmer().load_bitstream(filename)


def get_soc_constructor(target: str) -> Callable[..., soc.LiteXSoC]:
    """Returns the constructor for the target SoC from litex-boards module."""
    boards = {m.name for m in pkgutil.walk_packages(targets.__path__)}
    if target not in boards:
        s = ', '.join(sorted(boards))
        raise ValueError(f'Could not find "{target}" in supported boards: {s}')
    module = importlib.import_module(f'litex_boards.targets.{target}')
    return module.BaseSoC


def main():
    parser = argparse.ArgumentParser(
        'Determine purpose (load software or hardware).', add_help=False)
    parser.add_argument('--software-load',
                        action='store_true',
                        help='Perform pre-lxterm loading procedures.')
    parser.add_argument('--software-path', help='Path to software to load')
    parser.add_argument('--load-only', action='store_true',
                        help='Program an existing bitstream without constructing a SoC')
    parser.add_argument('--bitstream-file', help='Exact bitstream filename to load')
    parser.add_argument('--target', default='digilent_arty')
    parser.add_argument('--variant')
    parser.add_argument('--toolchain')
    purpose, _ = parser.parse_known_args()

    if purpose.load_only:
        if not purpose.bitstream_file:
            parser.error('--load-only requires --bitstream-file')
        if purpose.software_load:
            parser.error('--load-only cannot be combined with --software-load')
        load_bitstream_file(purpose.target, purpose.bitstream_file,
                            purpose.variant, purpose.toolchain)
        return

    args = parse_workflow_args()
    assert not (args.with_ethernet and args.with_etherbone)
    workflow = workflow_factory(args.target)(args,
                                             get_soc_constructor(args.target))

    # Determine if call to code was for loading software or hardware/bios.
    if purpose.software_load == True:
        workflow.software_load(purpose.software_path)
    else:
        workflow.run()


if __name__ == "__main__":
    main()
