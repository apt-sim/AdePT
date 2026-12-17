#! /usr/bin/env python3

# SPDX-FileCopyrightText: 2025 CERN
# SPDX-License-Identifier: Apache-2.0

import argparse
import os
import re


def generate_macro(template_path, output_path, args):
    # Read the template file
    with open(template_path, 'r') as template_file:
        template_content = template_file.read()

    # Validate that every placeholder present in the template has a concrete
    # value before writing the macro.
    placeholders = set(re.findall(r"\$(\w+)", template_content))

    args_dict = vars(args)

    missing = [
        p for p in placeholders
        if p in args_dict and args_dict[p] is None
    ]
    if missing:
        raise ValueError(
            f"Missing required arguments for template: {', '.join(missing)}"
        )

    # Expand the template placeholders into a concrete macro for one scenario.
    macro_content = template_content.replace("$gdml_name", str(args.gdml_name))

    macro_content = macro_content.replace("$num_threads", str(args.num_threads))
    macro_content = macro_content.replace("$num_events", str(args.num_events))
    macro_content = macro_content.replace("$num_trackslots", str(args.num_trackslots))
    macro_content = macro_content.replace("$num_hitslots", str(args.num_hitslots))
    macro_content = macro_content.replace("$cpu_capacity_factor", str(args.cpu_capacity_factor))
    macro_content = macro_content.replace("$device_stack_limit", str(args.device_stack_limit))
    if args.finish_last_n_particles_on_cpu > 0:
        finish_last_n_particles_on_cpu = (
            f"/adept/FinishLastNParticlesOnCPU {args.finish_last_n_particles_on_cpu}"
        )
    else:
        finish_last_n_particles_on_cpu = ""
    macro_content = macro_content.replace(
        "$finish_last_n_particles_on_cpu",
        finish_last_n_particles_on_cpu,
    )
    macro_content = macro_content.replace(
        "$direct_handoff",
        "/adept/directHandoff true" if str(args.direct_handoff) == "True" else "",
    )
    if args.covfie_bfield_file:
        field_setup = (
            f"/detector/setCovfieBfieldFile {args.covfie_bfield_file}\n"
            f"/adept/setCovfieBfieldFile {args.covfie_bfield_file}"
        )
    elif any(float(component) != 0.0 for component in args.detector_field.split()):
        field_setup = f"/detector/setField {args.detector_field} tesla"
    else:
        # No field command: ADEPT_USE_EXT_BFIELD builds reject /detector/setField, also for a zero vector.
        field_setup = ""
    macro_content = macro_content.replace("$field_setup", field_setup)
    macro_content = macro_content.replace("$adept_seed", str(args.adept_seed))
    macro_content = macro_content.replace("$gun_type", str(args.gun_type))
    macro_content = macro_content.replace("$gun_number", str(args.gun_number))
    macro_content = macro_content.replace("$track_in_all_regions", str(args.track_in_all_regions))
    macro_content = macro_content.replace(
        "$call_user_stepping_action",
        # Emit the command only when explicitly requested so templates can keep
        # the callback lines optional.
        "/adept/CallUserSteppingAction true\n/adept/returnAllSteps true" if str(args.call_user_stepping_action) == "True" else "",
    )
    macro_content = macro_content.replace(
        "$call_user_tracking_action",
        "/adept/CallUserTrackingAction true\n/adept/returnFirstAndLastStep true" if str(args.call_user_tracking_action) == "True" else "",
    )

    if str(args.gun_type) == "hepmc":
        hepmc_part = "/generator/hepmcAscii/maxevents 256 \n\
                      /generator/hepmcAscii/firstevent 0 \n\
                      /generator/hepmcAscii/open $event_file \n\
                      /generator/hepmcAscii/verbose 0"
        macro_content = macro_content.replace("$hepmc_part", hepmc_part)
        macro_content = macro_content.replace("$event_file", str(args.event_file))
    else:
        macro_content = macro_content.replace("$hepmc_part", str(""))

    # Regions should be a comma-separated list of region names.
    region_part = []
    for i in args.regions.split(","):
        region = i.strip()
        if region:  # Empty regions list or empty region name
            region_part.append(f"/adept/addGPURegion {region}")
    region_part = "\n".join(region_part)
    macro_content = macro_content.replace("$regions", region_part)

    # Add removeGPURegion commands.
    removed_region_part = []
    for i in args.removed_regions.split(","):
        region = i.strip()
        if region:
            removed_region_part.append(f"/adept/removeGPURegion {region}")
    removed_region_part = "\n".join(removed_region_part)
    macro_content = macro_content.replace("$removed_regions", removed_region_part)

    # Woodcock tracking regions should be a comma-separated list of region names.
    wdt_region_part = []
    for i in args.wdt_regions.split(","):
        wdt_region = i.strip()
        if wdt_region:  # Empty wdt regions list or empty region name
            wdt_region_part.append(f"/adept/addWDTRegion {wdt_region}")
    wdt_region_part = "\n".join(wdt_region_part)
    macro_content = macro_content.replace("$wdt_regions", wdt_region_part)

    # Write the output macro file
    with open(output_path, 'w') as output_file:
        output_file.write(macro_content)

    print(f"Macro file generated: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate Geant4 macro file from template.")
    parser.add_argument("--template", help="Path to the macro template file.")
    parser.add_argument("--output", help="Path to save the generated macro file.")
    parser.add_argument("--gdml_name", help="Path to the GDML geometry file.")
    parser.add_argument("--num_threads", type=int, help="Number of threads to use.")
    parser.add_argument("--num_events", type=int, help="Number of events to simulate.")
    parser.add_argument("--num_trackslots", type=int, default=3,
                        help="Number of trackslots in million. Should be chosen according to the GPU memory")
    parser.add_argument("--num_hitslots", type=int, default=12,
                        help="Number of hitslots in million. Should be chosen according to the GPU memory")
    parser.add_argument("--cpu_capacity_factor", type=float, default=2.5,
                        help="CPU staging capacity factor for scored hits (default: 2.5)")
    parser.add_argument("--device_stack_limit", type=int, default=8192,
                        help="Device stack limit in bytes (default: 8192).")
    parser.add_argument("--finish_last_n_particles_on_cpu", type=int, default=0,
                        help="Finish the last N in-flight particles of each event on CPU (default: 0)")
    parser.add_argument("--direct_handoff", default="False",
                        help="True or False: hand returned tracks back to Geant4 as they arrive (not reproducible)")
    parser.add_argument("--detector_field", type=str, default="0 0 0",
                        help="Constant magnetic field vector in tesla, format: 'Bx By Bz' (default: '0 0 0', no field command)")
    parser.add_argument("--covfie_bfield_file", type=str, default="",
                        help="Path to a Covfie magnetic field file. If set, detector_field is ignored.")
    parser.add_argument("--adept_seed", type=int, default=1234567,
                        help="Base seed for AdePT RNG (default: 1234567)")
    parser.add_argument("--gun_type", default="setDefault",
                        help="Type of particle gun. Must be 'hepmc' or 'setDefault'.")
    parser.add_argument("--gun_number", type=int, default=100,
                        help="Number of primary particles per event (default: 100)")
    parser.add_argument("--event_file", help="Path to the hepmc3 event file")
    parser.add_argument("--track_in_all_regions", default="True", help="True or False")
    parser.add_argument("--call_user_stepping_action", default="False", help="True or False")
    parser.add_argument("--call_user_tracking_action", default="False", help="True or False")
    parser.add_argument("--regions", type=str, required=False, default="",
                        help="Comma-separated list of regions in which to do GPU transport, only if track_in_all_regions is False")
    parser.add_argument("--removed_regions", type=str, required=False, default="",
                        help="Comma-separated list of regions to exclude when track_in_all_regions is True")
    parser.add_argument("--wdt_regions", type=str, required=False, default="",
                        help="Comma-separated list of Woodcock tracking regions")
    args = parser.parse_args()

    if str(args.gun_type) not in ["hepmc", "setDefault"]:
        print("Error: --gun_type must either be 'hepmc' or 'setDefault'.")
        exit(1)

    # Validate template file path before trying to expand placeholders.
    if not os.path.exists(args.template):
        print(f"Error: Template file not found: {args.template}")
        exit(1)

    # Generate the macro file.
    generate_macro(
        template_path=args.template,
        output_path=args.output,
        args=args
    )


if __name__ == "__main__":
    main()
