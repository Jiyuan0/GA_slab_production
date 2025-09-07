import pandas as pd
import random
import math
import copy
from collections import defaultdict
import matplotlib.pyplot as plt
from itertools import groupby
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import os
import time
from multiprocessing import Pool
from typing import Tuple, Dict
  
def slab_setup_diff_for_time(w1, h1, w2, h2):
    # Return 0 if all the same, 0 if 1 difference, 1 if 2+ differences.
    diff = (w1 != w2) + (h1 != h2)
    return 0 if diff <= 1 else 1

def slab_setup_diff_for_cost(w1, h1, w2, h2):
    diff = (w1 != w2) + (h1 != h2)
    return 0 if diff == 0 else 1 if diff == 1 else 2 

def slab_batch_arrangement(slab_ids, slab_dimensions, max_production_length, length_delta_to_meet_strength_requirement):
    batches = []
    current_batch = []
    current_length = 0
    
    for slab_id in slab_ids:
        slab_length, slab_width, slab_height = slab_dimensions[slab_id]
        if not current_batch:
            current_batch.append(slab_id)
            current_length = slab_length
            base_cross_section = (slab_width, slab_height)
            base_length = slab_length
        else:
            curr_cross_section = (slab_width, slab_height)
            length_diff = abs(slab_length - base_length)
            total_length_ok = current_length + slab_length <= max_production_length
            cross_section_ok = curr_cross_section == base_cross_section
            length_diff_ok = length_diff <= length_delta_to_meet_strength_requirement
            if cross_section_ok and total_length_ok and length_diff_ok:
                current_batch.append(slab_id)
                current_length += slab_length
            else:
                batches.append(current_batch)
                current_batch = [slab_id]
                current_length = slab_length
                base_cross_section = (slab_width, slab_height)
                base_length = slab_length
    
    if current_batch:
        batches.append(current_batch)
    
    return batches

def initial_slab_sequence_population_respect_erection_generation(
    slab_production_data,
    slab_erection_date,
    num_slab_tables,
    max_production_length,
    num_initial_solutions,
    length_delta_to_meet_strength_requirement,
    date_delta=0,
    erection_date_delta=1
):
    """Generate `num_initial_solutions` table‐assignment solutions without parallelism."""
    # Precompute each slab’s (length, width, height)
    slab_dimensions = {
        slab['id']: (slab['length'], slab['width'], slab['height'])
        for slab in slab_production_data
    }

    population = {}

    for sol_id in range(num_initial_solutions):
        tables = {f"table_{t+1}": [] for t in range(num_slab_tables)}
        remaining_slabs = slab_production_data.copy()

        while remaining_slabs:
            for table_idx in range(num_slab_tables):
                if not remaining_slabs:
                    break

                table_name = f"table_{table_idx + 1}"

                # find earliest adjusted erection date
                min_date = min(
                    slab_erection_date[slab['id']] + date_delta
                    for slab in remaining_slabs
                )
                max_select_date = min_date + erection_date_delta

                # filter by that window
                eligible = [
                    slab for slab in remaining_slabs
                    if min_date <= slab_erection_date[slab['id']] + date_delta <= max_select_date
                ]

                if not eligible:
                    continue

                # start a new batch
                base = random.choice(eligible)
                batch = [base['id']]
                base_length = slab_dimensions[base['id']][0]
                cs_base = slab_dimensions[base['id']][1:]
                current_length = base_length
                remaining_slabs.remove(base)

                # try to append more slabs to this batch
                for slab in sorted(remaining_slabs, key=lambda x: slab_erection_date[x['id']] + date_delta):
                    sid = slab['id']
                    length, width, height = slab_dimensions[sid]
                    if (
                        (width, height) == cs_base
                        and current_length + length <= max_production_length
                        and abs(length - base_length) <= length_delta_to_meet_strength_requirement
                    ):
                        batch.append(sid)
                        current_length += length
                        remaining_slabs.remove(slab)

                tables[table_name].append(batch)

        population[f"solution_{sol_id + 1}"] = tables

    return population

def initial_slab_sequence_population_respect_dimension_generation(
    slab_production_data,
    num_slab_tables,
    num_initial_solutions,
    max_production_length,
    length_delta_to_meet_strength_requirement
):
    """
    Generate `num_initial_solutions` table‐assignment solutions sequentially,
    grouping by cross‐section and respecting max length and length‐difference constraints.
    """
    # Precompute each slab’s (length, width, height)
    slab_dimensions = {
        slab['id']: (slab['length'], slab['width'], slab['height'])
        for slab in slab_production_data
    }

    # Group slabs by their cross‐section (width, height)
    cross_section_groups = defaultdict(list)
    for slab in slab_production_data:
        cs = (slab['width'], slab['height'])
        cross_section_groups[cs].append(slab['id'])
    
    population = {}

    for sol_id in range(num_initial_solutions):
        tables = {f"table_{t+1}": [] for t in range(num_slab_tables)}
        all_batches = []

        # Build batches per cross‐section
        for cross_section, slab_ids in cross_section_groups.items():
            if sol_id == 0:
                # deterministic first solution: sort by length
                sorted_ids = sorted(slab_ids, key=lambda sid: slab_dimensions[sid][0])
            else:
                # randomize order for subsequent solutions
                sorted_ids = slab_ids.copy()
                random.shuffle(sorted_ids)

            # create batches respecting max_length & length_delta constraints
            batches = slab_batch_arrangement(
                sorted_ids,
                slab_dimensions,
                max_production_length,
                length_delta_to_meet_strength_requirement
            )
            for batch in batches:
                all_batches.append((cross_section, batch))

        # sort batches by cross‐section for consistent table assignment
        all_batches.sort(key=lambda x: x[0])

        if sol_id == 0:
            # round‐robin across tables, but only advance index once a table has >1 batch
            table_idx = 0
            for _, batch in all_batches:
                tbl = f"table_{table_idx + 1}"
                tables[tbl].append(batch)
                if len(tables[tbl]) > 1:
                    table_idx = (table_idx + 1) % num_slab_tables
        else:
            # simple round‐robin assignment
            for i, (_, batch) in enumerate(all_batches):
                tbl = f"table_{(i % num_slab_tables) + 1}"
                tables[tbl].append(batch)

            # within each table, shuffle batches of the same cross‐section
            for tbl, batch_list in tables.items():
                if len(batch_list) <= 1:
                    continue
                # gather indices by cross‐section
                cs_indices = defaultdict(list)
                for idx, batch in enumerate(batch_list):
                    first_slab = batch[0]
                    cs = (slab_dimensions[first_slab][1], slab_dimensions[first_slab][2])
                    cs_indices[cs].append(idx)
                # shuffle within each group
                for indices in cs_indices.values():
                    if len(indices) > 1:
                        shuffled = [batch_list[i] for i in indices]
                        random.shuffle(shuffled)
                        for idx, new_batch in zip(indices, shuffled):
                            batch_list[idx] = new_batch

        population[f"solution_{sol_id + 1}"] = tables

    return population

def slab_production_start_time_given_sequence(
    solutions_dict,
    slab_production_data,
    slab_dimensions,
    t_slab,
    t_setup,
    current_day
):
    # Extract erection dates for bounds (not used in your latest, but kept for context)
    slab_erection_date = {s['id']: s['install_day'] for s in slab_production_data}
    latest_erection_date = current_day + 10  # Your fixed upper bound
    
    #print solutions_dict
    print(solutions_dict)
    print (slab_production_data)
 
    
    slab_start_times = {}
    slab_finish_times = {}
    
    for sol_name, table_assignment in solutions_dict.items():
        slab_start_times[sol_name] = {}
        slab_finish_times[sol_name] = {}
        batch_finish_times = {}  # Temporary storage for batch finish times
        
        for table_name, batch_list in table_assignment.items():
            if not batch_list:
                continue
            
            num_batches = len(batch_list)
            
            # Set bounds for the first batch
            earliest_bound = current_day + 1  # Next day
            latest_bound = latest_erection_date  # Fixed at current_day + 10
            
            if earliest_bound > latest_bound:
                raise ValueError(f"No valid days for table {table_name} in solution {sol_name}")
            
            # Random start time for the first batch
            first_batch_start = random.randint(earliest_bound, latest_bound)
            first_batch_idx = (table_name, 0)
            batch_finish_times[first_batch_idx] = first_batch_start + t_slab
            
            # Assign times to all slabs in the first batch
            for slab_id in batch_list[0]:
                slab_start_times[sol_name][slab_id] = first_batch_start
                slab_finish_times[sol_name][slab_id] = first_batch_start + t_slab
            
            # Calculate start times for subsequent batches
            for i in range(1, num_batches):
                prev_batch_idx = (table_name, i - 1)
                curr_batch_idx = (table_name, i)
                
                # Get representative dimensions (use first slab in each batch)
                prev_batch = batch_list[i - 1]
                curr_batch = batch_list[i]
                prev_slab_id = prev_batch[0]  # First slab represents batch
                curr_slab_id = curr_batch[0]
                l1, w1, h1 = slab_dimensions[prev_slab_id]
                l2, w2, h2 = slab_dimensions[curr_slab_id]
                
                # Calculate setup time based on dimensional difference
                diff_factor = slab_setup_diff_for_time(w1, h1, w2, h2)
                setup_time = diff_factor * t_setup
                
                # Previous batch's finish time + setup determines earliest start
                prev_finish = batch_finish_times[prev_batch_idx]
                earliest_possible_start = prev_finish + setup_time
                
                # Random start within a 3-day window after earliest start
                upper_bound = earliest_possible_start + 3
                curr_batch_start = random.randint(earliest_possible_start, upper_bound)
                batch_finish_times[curr_batch_idx] = curr_batch_start + t_slab
                
                # Assign times to all slabs in the current batch
                for slab_id in curr_batch:
                    slab_start_times[sol_name][slab_id] = curr_batch_start
                    slab_finish_times[sol_name][slab_id] = curr_batch_start + t_slab
    
    return slab_start_times, slab_finish_times

def slab_transportation_start_time_given_production(
    all_production_finish_times,
    slab_delivery_WFP,
    slab_delivery_producing,
    slab_delivery_factory_inventory,
    t_curing,
    t_delivery,
    current_day
):
    # Extract erection dates for bounds
    slab_erection_date = {s['id']: s['install_day'] for s in slab_delivery_WFP + slab_delivery_producing + slab_delivery_factory_inventory}
    
    all_delivery_start_times = {}
    all_delivery_arrival_times = {}
    
    for sol_name, slab_finish_times in all_production_finish_times.items():
        slab_delivery_start_times = {}
        slab_delivery_arrival_times = {}
        
        # Case 1: Slabs from slab_delivery_WFP (Waiting for Production, now scheduled)
        for slab in slab_delivery_WFP:
            slab_id = slab['id']
            if slab_id in slab_finish_times:  # Only scheduled slabs have finish times
                production_finish = slab_finish_times[slab_id]
                earliest_delivery = production_finish + t_curing
                latest_delivery = earliest_delivery + 10
                if earliest_delivery > latest_delivery:
                    raise ValueError(f"No valid delivery start time for slab {slab_id} in solution {sol_name}")
                delivery_start = random.randint(int(earliest_delivery), int(latest_delivery))
                slab_delivery_start_times[slab_id] = delivery_start
                slab_delivery_arrival_times[slab_id] = delivery_start + t_delivery
        
        # Case 2: Slabs from slab_delivery_producing (Producing, now in factory curing)
        for slab in slab_delivery_producing:
            slab_id = slab['id']
            earliest_delivery = current_day + 1 + t_curing
            latest_delivery = earliest_delivery + 10
            if earliest_delivery > latest_delivery:
                raise ValueError(f"No valid delivery start time for slab {slab_id} in solution {sol_name}")
            delivery_start = random.randint(int(earliest_delivery), int(latest_delivery))
            slab_delivery_start_times[slab_id] = delivery_start
            slab_delivery_arrival_times[slab_id] = delivery_start + t_delivery
        
        # Case 3: Slabs from slab_delivery_factory_inventory (Factory Inventory)
        for slab in slab_delivery_factory_inventory:
            slab_id = slab['id']
            earliest_delivery = current_day + 1
            latest_delivery = earliest_delivery + 10
            if earliest_delivery > latest_delivery:
                raise ValueError(f"No valid delivery start time for slab {slab_id} in solution {sol_name}")
            delivery_start = random.randint(int(earliest_delivery), int(latest_delivery))
            slab_delivery_start_times[slab_id] = delivery_start
            slab_delivery_arrival_times[slab_id] = delivery_start + t_delivery
        
        all_delivery_start_times[sol_name] = slab_delivery_start_times
        all_delivery_arrival_times[sol_name] = slab_delivery_arrival_times
    
    return all_delivery_start_times, all_delivery_arrival_times

def slab_create_initial_population_with_start_times(
    slab_production_data,
    slab_delivery_WFP,
    slab_delivery_producing,
    slab_delivery_factory_inventory,
    slab_dimensions,
    slab_erection_date,
    num_slab_tables,
    max_production_length,
    length_delta_to_meet_strength_requirement,
    num_initial_population,
    t_slab,
    t_setup,
    t_delivery,
    t_curing,
    current_day
):

    # # Step 1: Create solutions using both sequence generation methods
    # half_population = num_initial_population // 2
    # remaining_population = num_initial_population - half_population

    # Erection-based sequences
    erection_solutions = initial_slab_sequence_population_respect_erection_generation(
        slab_production_data=slab_production_data,
        slab_erection_date=slab_erection_date,
        num_slab_tables=num_slab_tables,
        max_production_length=max_production_length,
        num_initial_solutions=num_initial_population,
        length_delta_to_meet_strength_requirement=length_delta_to_meet_strength_requirement,
        date_delta=0,
        erection_date_delta=1
    )

    # # Dimension-based sequences
    # dimension_solutions = initial_slab_sequence_population_respect_dimension_generation(
    #     slab_production_data=slab_production_data,
    #     num_slab_tables=num_slab_tables,
    #     num_initial_solutions=remaining_population,
    #     max_production_length=max_production_length,
    #     length_delta_to_meet_strength_requirement=length_delta_to_meet_strength_requirement
    # )

    # Combine solutions into a single dictionary, maintaining naming convention
    solutions = {}
    for i, (sol_name, sol_data) in enumerate(erection_solutions.items(), 1):
        solutions[f"date_solution_{i}"] = sol_data
    # for i, (sol_name, sol_data) in enumerate(dimension_solutions.items(), half_population + 1):
    #     solutions[f"dimension_solution_{i}"] = sol_data

    # Step 2: Compute production start & finish times for each solution
    all_production_start_times, all_production_finish_times = slab_production_start_time_given_sequence(
        solutions_dict=solutions,
        slab_production_data=slab_production_data,
        slab_dimensions=slab_dimensions,
        t_slab=t_slab,
        t_setup=t_setup,
        current_day=current_day
    )

    # Step 3: Compute transportation start & arrival times, including all delivery cases
    all_delivery_start_times, all_delivery_arrival_times = slab_transportation_start_time_given_production(
        all_production_finish_times=all_production_finish_times,
        slab_delivery_WFP=slab_delivery_WFP,
        slab_delivery_producing=slab_delivery_producing,
        slab_delivery_factory_inventory=slab_delivery_factory_inventory,
        t_curing=t_curing,
        t_delivery=t_delivery,
        current_day=current_day
    )

    # Step 4: Combine all information into final population
    final_population = {}
    for sol_name, table_data in solutions.items():
        # Collect all slab IDs with delivery times
        all_delivery_slab_ids = set(all_delivery_start_times[sol_name].keys())

        # Combine assignments, production, and transportation schedules
        combined = {
            'table_assignments': table_data,  # Lists of slab IDs for 'waiting' slabs
            'slab_production_start_times': all_production_start_times[sol_name],  # For 'waiting' slabs only
            'slab_production_finish_times': all_production_finish_times[sol_name],  # For 'waiting' slabs only
            'slab_delivery_start_times': {slab_id: all_delivery_start_times[sol_name].get(slab_id, None) for slab_id in all_delivery_slab_ids},
            'slab_delivery_arrival_times': {slab_id: all_delivery_arrival_times[sol_name].get(slab_id, None) for slab_id in all_delivery_slab_ids}
        }

        # Step 5: Double-check the count of slabs
        # Count 'waiting' slabs in tables (production)
        total_slabs_in_tables = sum(len(batch) for batches in table_data.values() for batch in batches)
        total_slabs_with_production = len(all_production_start_times[sol_name])  # Should match 'waiting' slabs

        # Count all delivery slabs (WFP, producing, factory inventory)
        total_slabs_with_delivery = len(all_delivery_slab_ids)

        if total_slabs_in_tables != total_slabs_with_production:
            print(f"[Warning] In {sol_name}, mismatch: "
                  f"{total_slabs_in_tables} slabs in tables, "
                  f"{total_slabs_with_production} production start times computed.")

        # Check if all delivery slabs are included
        expected_delivery_slabs = len(slab_delivery_WFP) + len(slab_delivery_producing) + len(slab_delivery_factory_inventory)
        if total_slabs_with_delivery != expected_delivery_slabs:
            missing_slabs = []
            for slab_list in [slab_delivery_WFP, slab_delivery_producing, slab_delivery_factory_inventory]:
                for slab in slab_list:
                    slab_id = slab['id']
                    if slab_id not in all_delivery_start_times[sol_name]:
                        missing_slabs.append(slab_id)
            print(f"[Warning] In {sol_name}, mismatch: "
                  f"{expected_delivery_slabs} expected delivery slabs, "
                  f"{total_slabs_with_delivery} delivery times computed. Missing slabs: {missing_slabs}")

        final_population[sol_name] = combined

    return final_population

def slab_count_factory_inventory_daily(slab_production_finish_times, slab_delivery_start_times, 
                                     slab_delivery_producing, slab_delivery_factory_inventory, 
                                     t_slab, t_curing, current_day):
    inventory_changes = defaultdict(int)

    # Case 1: WFP slabs
    for slab_id, finish_time in slab_production_finish_times.items():
        inventory_day = int(finish_time + t_curing)  # Ensure integer
        inventory_changes[inventory_day] += 1

    # Case 2: Producing slabs
    producing_finish_day = int(current_day + t_slab + t_curing)  # Ensure integer
    num_producing = len(slab_delivery_producing)
    if num_producing > 0:
        inventory_changes[producing_finish_day] += num_producing

    # Case 3: Decrement on delivery
    for slab_id, delivery_time in slab_delivery_start_times.items():
        delivery_day = int(delivery_time)  # Ensure integer
        inventory_changes[delivery_day] -= 1

    initial_inventory = len(slab_delivery_factory_inventory)
    all_days = set(inventory_changes.keys())
    all_days.add(int(current_day))  # Ensure current_day is integer
    
    # Convert all days to integers
    all_days = {int(day) for day in all_days}
    
    min_day = min(all_days) if all_days else int(current_day)
    max_day = max(all_days) if all_days else int(current_day)

    cumulative_inventory = {}
    running_total = initial_inventory

    for day in range(min_day, max_day + 1):
        running_total += inventory_changes.get(day, 0)
        cumulative_inventory[day] = max(running_total, 0)

    return cumulative_inventory

def slab_count_onsite_inventory_daily(slab_delivery_arrival_times, slab_erection_date, slab_delivering, slab_onsite_WFE, t_delivery, current_day):
    inventory_changes = defaultdict(int)
    initial_onsite = len(slab_onsite_WFE)
    all_erection_days = []
    all_arrival_days = []

    # Case 1: Initial onsite slabs
    for slab in slab_onsite_WFE:
        slab_id = slab['id']
        erection_day = slab_erection_date.get(slab_id, float('inf'))
        if erection_day < float('inf'):
            inventory_changes[erection_day] -= 1
            all_erection_days.append(erection_day)

    # Case 2-3: Delivered slabs
    for slab_id, arrival_time in slab_delivery_arrival_times.items():
        erection_day = slab_erection_date.get(slab_id, float('inf'))
        arrival_day = int(arrival_time)

        all_erection_days.append(erection_day)
        all_arrival_days.append(arrival_day)

        if arrival_day >= erection_day or erection_day == float('inf'):
            continue

        inventory_changes[arrival_day] += 1
        inventory_changes[erection_day] -= 1

    # Case 4: Delivering slabs
    delivering_day = int(current_day + t_delivery)
    num_delivering = len(slab_delivering)
    if num_delivering > 0:
        inventory_changes[delivering_day] += num_delivering
        all_arrival_days.append(delivering_day)
    
    for slab in slab_delivering:
        slab_id = slab['id']
        erection_day = slab_erection_date.get(slab_id, float('inf'))
        if erection_day < float('inf'):
            inventory_changes[erection_day] -= 1
            all_erection_days.append(erection_day)

    max_erection = max(all_erection_days) if all_erection_days else current_day
    max_arrival = max(all_arrival_days) if all_arrival_days else current_day
    max_day = max(max_erection, max_arrival, current_day)

    cumulative_inventory = {}
    running_total = initial_onsite
    
    for day in range(current_day, max_day + 1):
        running_total += inventory_changes.get(day, 0)
        cumulative_inventory[day] = max(running_total, 0)

    return cumulative_inventory

def calculate_slab_setup_cost(
    table_assignments, slab_dimensions, c_setup, table_current_dimension):
    """
    Calculates total setup cost for slab transitions between batches.
    
    Args:
        table_assignments: {table_name: [[slab1, slab2], [slab3], ...]}
        slab_dimensions: {slab_id: (length, width, height)}
        c_setup: Cost multiplier per setup
        table_current_dimension: {table_name: (default_length, default_width, default_height)}
    
    Returns:
        Total setup cost
    """
    total_setup = 0

    for table, batches in table_assignments.items():
        # Get default dimensions for this table
        default_dim = table_current_dimension.get(table)
        if default_dim is None:
            print(f"Warning: no default dimension for table '{table}'. Skipping.")
            continue
        default_l, default_w, default_h = default_dim

        # Process each batch sequence
        for i, batch in enumerate(batches):
            if not batch:
                continue

            # Get first slab in batch
            first_slab = batch[0]
            slab_dim = slab_dimensions.get(first_slab)
            if slab_dim is None:
                print(f"Warning: missing dimensions for slab '{first_slab}'. Skipping.")
                continue
            _, slab_w, slab_h = slab_dim

            # Cost from default to first batch OR between batches
            if i == 0:  # First batch - compare to default
                total_setup += slab_setup_diff_for_cost(
                    default_w, default_h, 
                    slab_w, slab_h
                ) * c_setup
            else:  # Compare to previous batch's last slab
                prev_batch = batches[i-1]
                if not prev_batch:
                    continue
                    
                last_prev_slab = prev_batch[-1]
                prev_dim = slab_dimensions.get(last_prev_slab)
                if prev_dim is None:
                    print(f"Warning: missing dimensions for slab '{last_prev_slab}'. Skipping.")
                    continue
                _, prev_w, prev_h = prev_dim
                
                total_setup += slab_setup_diff_for_cost(
                    prev_w, prev_h,
                    slab_w, slab_h
                ) * c_setup

    return total_setup

def calculate_slab_factory_inventory_cost(production_finish_dict, delivery_start_dict, slab_delivery_producing, slab_delivery_factory_inventory, t_slab, t_curing, current_day, c_factory_low, c_factory_high, SI_fac):
    fac_inv_t = slab_count_factory_inventory_daily(production_finish_dict, delivery_start_dict, slab_delivery_producing, slab_delivery_factory_inventory, t_slab, t_curing, current_day)
    if not fac_inv_t:
        return 0

    factory_inv_cost = 0
    for day, inv_level in fac_inv_t.items():
        if inv_level <= SI_fac:
            factory_inv_cost += inv_level * c_factory_low  # Cost per day
        else:
            factory_inv_cost += (SI_fac * c_factory_low) + (inv_level - SI_fac) * c_factory_high
    return factory_inv_cost

def calculate_onsite_inventory_cost(delivery_arrival_dict, slab_erection_date, slab_delivering, slab_onsite_WFE, t_delivery, current_day, c_onsite_low, c_onsite_high, SI_onsite):
    onsite_inv_d = slab_count_onsite_inventory_daily(delivery_arrival_dict, slab_erection_date, slab_delivering, slab_onsite_WFE, t_delivery, current_day)
    if not onsite_inv_d:
        return 0

    onsite_inv_cost = 0
    for day, inv_level in onsite_inv_d.items():
        inv_level = max(inv_level, 0)
        if inv_level <= SI_onsite:
            onsite_inv_cost += inv_level * c_onsite_low
        else:
            onsite_inv_cost += (SI_onsite * c_onsite_low) + (inv_level - SI_onsite) * c_onsite_high
    return onsite_inv_cost

def calculate_slab_late_delivery_penalty(delivery_arrival_dict, slab_erection_date, c_latedelivery):
    total_late = 0
    for slab_id, arrival_time in delivery_arrival_dict.items():
        erection_time = slab_erection_date.get(slab_id, float('inf'))
        delay = arrival_time - erection_time if erection_time < float('inf') and arrival_time > erection_time else 0
        if delay > 0:
            total_late += delay * c_latedelivery  # Cost per day
    return total_late

def calculate_slab_transportation_cost(delivery_start_dict, Q_vehicle, c_transportation):
    day_shipment_count = defaultdict(int)
    for slab_id, start_time in delivery_start_dict.items():
        day = int(start_time)
        day_shipment_count[day] += 1

    total_transport = sum(math.ceil(num_slabs / Q_vehicle) * c_transportation for num_slabs in day_shipment_count.values())
    return total_transport

def compute_slab_objective_cost(
    solutions_dict,
    slab_dimensions,
    slab_erection_date,
    slab_delivery_WFP,                # (unused here, but kept for signature consistency)
    slab_delivery_producing,
    slab_delivery_factory_inventory,
    slab_delivering,
    slab_onsite_WFE,
    params,
    all_times                         # tuple of (prod_start, prod_finish, del_start, del_arrival)
):
    prod_start_dict, prod_finish_dict, del_start_dict, del_arrival_dict = all_times
    costs = {}

    for name, sol in solutions_dict.items():
        # 1) Setup cost
        setup_cost = calculate_slab_setup_cost(
            sol['table_assignments'],
            slab_dimensions,
            params['c_setup'],
            params['table_current_dimension']
        )

        # 2) Factory inventory cost
        fac_inv_cost = calculate_slab_factory_inventory_cost(
            production_finish_dict   = prod_finish_dict[name],
            delivery_start_dict      = del_start_dict[name],
            slab_delivery_producing  = slab_delivery_producing,
            slab_delivery_factory_inventory = slab_delivery_factory_inventory,
            t_slab                   = params['t_slab'],
            t_curing                 = params['t_curing'],
            current_day              = params['current_day'],
            c_factory_low            = params['c_factory_low'],
            c_factory_high           = params['c_factory_high'],
            SI_fac                   = params['SI_fac']
        )

        # 3) On‑site inventory cost
        onsite_inv_cost = calculate_onsite_inventory_cost(
            delivery_arrival_dict = del_arrival_dict[name],
            slab_erection_date    = slab_erection_date,
            slab_delivering       = slab_delivering,
            slab_onsite_WFE       = slab_onsite_WFE,
            t_delivery            = params['t_delivery'],
            current_day           = params['current_day'],
            c_onsite_low          = params['c_onsite_low'],
            c_onsite_high         = params['c_onsite_high'],
            SI_onsite             = params['SI_onsite']
        )

        # 4) Late‐delivery penalty
        late_cost = calculate_slab_late_delivery_penalty(
            delivery_arrival_dict = del_arrival_dict[name],
            slab_erection_date    = slab_erection_date,
            c_latedelivery        = params['c_latedelivery']
        )

        # 5) Transportation cost
        trans_cost = calculate_slab_transportation_cost(
            delivery_start_dict = del_start_dict[name],
            Q_vehicle           = params['Q_vehicle'],
            c_transportation    = params['c_transportation']
        )

        # Total
        total_cost = setup_cost + fac_inv_cost + onsite_inv_cost + late_cost + trans_cost

        costs[name] = {
            'setup_cost':               setup_cost,
            'factory_inventory_cost':   fac_inv_cost,
            'onsite_inventory_cost':    onsite_inv_cost,
            'late_delivery_penalty':    late_cost,
            'transportation_cost':      trans_cost,
            'total_cost':               total_cost
        }

    return costs

def swap_batch_times(solution, batch1, batch2):
    """Swaps production and delivery times between two batches."""
    for time_key in ['slab_production_start_times', 'slab_production_finish_times', 'slab_delivery_start_times', 'slab_delivery_arrival_times']:
        for slab_id in batch1:
            if slab_id in solution[time_key]:
                for slab_id2 in batch2:
                    if slab_id2 in solution[time_key]:
                        solution[time_key][slab_id], solution[time_key][slab_id2] = solution[time_key][slab_id2], solution[time_key][slab_id]

def adjust_production_times_from_batch(solution, table_name, start_batch_idx, slab_dimensions, t_slab, t_setup, current_day, t_curing, t_delivery):
    """
    Adjusts production times from a specific batch index, propagating shifts as needed.
    Returns True if successful, False if infeasible.
    """
    batches = solution['table_assignments'].get(table_name, [])
    if not batches or start_batch_idx >= len(batches):
        return True
    
    affected_slab_ids = []

    for i in range(start_batch_idx, len(batches)):
        curr_batch = batches[i]
        if not curr_batch:
            continue
        
        # Use the first slab in the batch as representative
        curr_slab_id = curr_batch[0]
        if curr_slab_id not in solution['slab_production_start_times']:
            print(f"Warning: Slab {curr_slab_id} in batch {i} missing production start time.")
            return False
        
        if i == 0:
            earliest_start = current_day + 1
            setup_time = 0
        else:
            prev_batch = batches[i - 1]
            if not prev_batch:
                continue
            prev_slab_id = prev_batch[0]
            if prev_slab_id not in solution['slab_production_finish_times']:
                print(f"Warning: Previous batch slab {prev_slab_id} missing finish time.")
                return False
            l1, w1, h1 = slab_dimensions[prev_slab_id]
            l2, w2, h2 = slab_dimensions[curr_slab_id]
            diff_factor = slab_setup_diff_for_time(w1, h1, w2, h2)
            setup_time = diff_factor * t_setup
            prev_finish_time = solution['slab_production_finish_times'][prev_slab_id]
            earliest_start = prev_finish_time + setup_time
        
        curr_start_time = solution['slab_production_start_times'].get(curr_slab_id, float('inf'))
        if curr_start_time < earliest_start:
            shift_amount = earliest_start - curr_start_time
            for slab_id in curr_batch:
                solution['slab_production_start_times'][slab_id] += shift_amount
                solution['slab_production_finish_times'][slab_id] += shift_amount
                affected_slab_ids.append(slab_id)
        
        # Update finish times for the batch
        for slab_id in curr_batch:
            solution['slab_production_finish_times'][slab_id] = solution['slab_production_start_times'][slab_id] + t_slab
            if slab_id not in affected_slab_ids:
                affected_slab_ids.append(slab_id)

    # Adjust delivery times for affected slabs
    for slab_id in affected_slab_ids:
        if slab_id in solution['slab_production_finish_times']:
            production_finish_time = solution['slab_production_finish_times'][slab_id]
            earliest_delivery = production_finish_time + t_curing
            current_delivery_start = solution['slab_delivery_start_times'].get(slab_id, float('inf'))
            if current_delivery_start < earliest_delivery:
                solution['slab_delivery_start_times'][slab_id] = earliest_delivery
                solution['slab_delivery_arrival_times'][slab_id] = earliest_delivery + t_delivery
    
    return True

def recalculate_delivery_times(solution, affected_slab_ids, t_curing, t_delivery):
    """Recalculates delivery times for affected slabs."""
    for slab_id in affected_slab_ids:
        if slab_id in solution['slab_production_finish_times']:
            production_finish_time = solution['slab_production_finish_times'][slab_id]
            current_delivery_start = solution['slab_delivery_start_times'].get(slab_id, float('inf'))
            if current_delivery_start < production_finish_time + t_curing:
                new_delivery_start = production_finish_time + t_curing
                solution['slab_delivery_start_times'][slab_id] = new_delivery_start
                solution['slab_delivery_arrival_times'][slab_id] = new_delivery_start + t_delivery

def shift_amount_earlier(current_start_time, earliest_bound):
    if earliest_bound >= current_start_time:
        return current_start_time
    max_shift = current_start_time - earliest_bound
    if max_shift <= 0:
        return current_start_time
    shift_amount = random.randint(1, int(max_shift))
    return current_start_time - shift_amount

def shift_amount_later(current_start_time, latest_bound):
    """
    Shifts the production start time later by a random amount within the latest_bound.
    
    Args:
        current_start_time: Current production start time of the slab.
        latest_bound: The latest feasible start time (calculated externally).
    
    Returns:
        The new start time, or the original if no shift is possible.
    """
    if latest_bound <= current_start_time:
        return current_start_time
    max_shift = latest_bound - current_start_time
    if max_shift <= 0:
        return current_start_time
    shift_amount = random.randint(1, int(max_shift))
    return current_start_time + shift_amount

def GO1_batch_manipulation(solution, slab_dimensions, t_slab, t_setup, current_day, t_curing, t_delivery):
    """
    Manipulates the sequence of batches within or between tables.
    - Case 1: Swap within the same table.
    - Case 2: Swap between tables.
    """
    table_assignments = solution['table_assignments']
    num_slab_tables = len(table_assignments)
    original_solution = copy.deepcopy(solution)

    case = random.randint(1, 2)
    go_applied = f"GO1_Case_{case}"

    if case == 1:
        # Case 1: Swap within the same table
        if any(len(table_assignments[t]) >= 2 for t in table_assignments):
            table_name = random.choice([t for t in table_assignments if len(table_assignments[t]) >= 2])
            batch_list = table_assignments[table_name]
            idx1, idx2 = random.sample(range(len(batch_list)), 2)
            # Swap batches and their times
            batch1, batch2 = batch_list[idx1], batch_list[idx2]
            batch_list[idx1], batch_list[idx2] = batch2, batch1
            swap_batch_times(solution, batch1, batch2)
            solution['table_assignments'][table_name] = batch_list
            # Adjust times from the earlier index
            if not adjust_production_times_from_batch(solution, table_name, min(idx1, idx2), slab_dimensions, t_slab, t_setup, current_day, t_curing, t_delivery):
                solution = original_solution
                return solution

    elif case == 2 and num_slab_tables > 1:
        # Case 2: Swap between tables
        table1, table2 = random.sample(list(table_assignments.keys()), 2)
        batch_list1 = table_assignments[table1]
        batch_list2 = table_assignments[table2]
        if batch_list1 and batch_list2:
            idx1 = random.randint(0, len(batch_list1) - 1)
            idx2 = random.randint(0, len(batch_list2) - 1)
            # Swap batches and their times
            batch1, batch2 = batch_list1[idx1], batch_list2[idx2]
            batch_list1[idx1], batch_list2[idx2] = batch2, batch1
            swap_batch_times(solution, batch1, batch2)
            solution['table_assignments'][table1] = batch_list1
            solution['table_assignments'][table2] = batch_list2
            # Adjust times for both tables
            if not (adjust_production_times_from_batch(solution, table1, idx1, slab_dimensions, t_slab, t_setup, current_day, t_curing, t_delivery) and
                    adjust_production_times_from_batch(solution, table2, idx2, slab_dimensions, t_slab, t_setup, current_day, t_curing, t_delivery)):
                solution = original_solution
                return solution

    return solution

def GO2_shift_batch_production_earlier(solution, slab_dimensions, t_slab, t_setup, current_day, t_curing, t_delivery):
    """
    Shifts a randomly selected batch's production start time earlier.
    """
    table_name = random.choice([t for t in solution['table_assignments'] if solution['table_assignments'][t]])
    batch_list = solution['table_assignments'][table_name]
    if not batch_list:
        return solution

    batch_idx = random.randint(0, len(batch_list) - 1)
    batch = batch_list[batch_idx]
    if not batch:
        return solution

    # Use the first slab as representative
    slab_id = batch[0]
    if slab_id not in solution['slab_production_start_times']:
        print(f"Warning: Slab {slab_id} missing production start time.")
        return solution

    current_start_time = solution['slab_production_start_times'][slab_id]
    if batch_idx == 0:
        earliest_bound = current_day + 1
    else:
        prev_batch = batch_list[batch_idx - 1]
        if not prev_batch:
            return solution
        prev_slab_id = prev_batch[0]
        if prev_slab_id not in solution['slab_production_finish_times']:
            print(f"Warning: Previous batch slab {prev_slab_id} missing finish time.")
            return solution
        l1, w1, h1 = slab_dimensions[prev_slab_id]
        l2, w2, h2 = slab_dimensions[slab_id]
        diff_factor = slab_setup_diff_for_time(w1, h1, w2, h2)
        setup_time = diff_factor * t_setup
        prev_finish_time = solution['slab_production_finish_times'][prev_slab_id]
        earliest_bound = prev_finish_time + setup_time

    new_start_time = shift_amount_earlier(current_start_time, earliest_bound)
    if new_start_time == current_start_time:
        return solution

    shift_amount = current_start_time - new_start_time
    for slab_id in batch:
        solution['slab_production_start_times'][slab_id] = new_start_time
        solution['slab_production_finish_times'][slab_id] = new_start_time + t_slab
        if slab_id in solution['slab_delivery_start_times']:
            current_delivery_start = solution['slab_delivery_start_times'][slab_id]
            new_delivery_start = current_delivery_start - shift_amount
            solution['slab_delivery_start_times'][slab_id] = new_delivery_start
            solution['slab_delivery_arrival_times'][slab_id] = new_delivery_start + t_delivery

    affected_slab_ids = batch
    recalculate_delivery_times(solution, affected_slab_ids, t_curing, t_delivery)
    return solution

def GO3_shift_batch_production_later(solution, slab_dimensions, t_slab, t_setup, t_curing, t_delivery):
    """
    Shifts a randomly selected batch's production start time later.
    - Calculates the latest feasible start time based on the next batch's start time and setup time.
    - Shifts all slabs in the batch to the same new start time.
    - Updates delivery times for affected slabs.
    """
    table_name = random.choice([t for t in solution['table_assignments'] if solution['table_assignments'][t]])
    batch_list = solution['table_assignments'][table_name]
    if not batch_list:
        return solution

    tried_indices = set()
    num_batches = len(batch_list)

    while len(tried_indices) < num_batches:
        remaining_indices = [idx for idx in range(num_batches) if idx not in tried_indices]
        batch_idx = random.choice(remaining_indices)
        tried_indices.add(batch_idx)

        batch = batch_list[batch_idx]
        if not batch:
            continue

        slab_id = batch[0]  # Use the first slab as the representative
        if slab_id not in solution['slab_production_start_times']:
            print(f"Warning: Slab {slab_id} missing production start time.")
            continue
        if slab_id not in solution['slab_production_finish_times']:
            print(f"Warning: Slab {slab_id} missing production finish time.")
            continue

        current_start_time = solution['slab_production_start_times'][slab_id]
        current_finish_time = solution['slab_production_finish_times'][slab_id]
        next_start_time = float('inf') if batch_idx + 1 >= len(batch_list) else solution['slab_production_start_times'].get(batch_list[batch_idx + 1][0], float('inf'))
        next_slab_id = batch_list[batch_idx + 1][0] if batch_idx + 1 < len(batch_list) else None
        is_last_batch = (batch_idx + 1 >= len(batch_list))

        # Calculate the latest feasible start time
        if is_last_batch or next_start_time == float('inf'):
            latest_bound = current_start_time + 5  # Arbitrary 5-day limit for last batch
        else:
            if slab_id is None or next_slab_id is None or slab_id not in slab_dimensions or next_slab_id not in slab_dimensions:
                latest_bound = current_start_time + 5  # Fallback if dimensions are unavailable
            else:
                l1, w1, h1 = slab_dimensions[slab_id]
                l2, w2, h2 = slab_dimensions[next_slab_id]
                if None in (l1, w1, h1, l2, w2, h2):
                    print(f"Warning: Invalid dimensions for slab {slab_id} or {next_slab_id}: {slab_dimensions.get(slab_id)} or {slab_dimensions.get(next_slab_id)}. Using fallback latest_bound.")
                    latest_bound = current_start_time + 5
                else:
                    diff_factor = slab_setup_diff_for_time(w1, h1, w2, h2)
                    setup_time = diff_factor * t_setup
                    # Constraint: (new_start_time + t_slab) + setup_time <= next_start_time
                    # So: new_start_time <= next_start_time - setup_time - t_slab
                    latest_bound = next_start_time - setup_time - t_slab
                    latest_bound = max(current_start_time, min(latest_bound, current_start_time + 5))  # Cap at 5 days

        new_start_time = shift_amount_later(current_start_time, latest_bound)
        if new_start_time == current_start_time:
            continue

        # Update all slabs in the selected batch
        affected_slab_ids = batch
        shift_amount = new_start_time - current_start_time
        for slab_id in batch:
            if slab_id not in solution['slab_production_start_times']:
                print(f"Warning: Slab {slab_id} missing production start time. Skipping slab.")
                continue
            solution['slab_production_start_times'][slab_id] = new_start_time
            solution['slab_production_finish_times'][slab_id] = new_start_time + t_slab
            if slab_id in solution['slab_delivery_start_times']:
                current_delivery_start = solution['slab_delivery_start_times'][slab_id]
                new_delivery_start = current_delivery_start + shift_amount
                solution['slab_delivery_start_times'][slab_id] = new_delivery_start
                solution['slab_delivery_arrival_times'][slab_id] = new_delivery_start + t_delivery

        # Recalculate delivery times for affected slabs
        affected_slab_ids = [sid for sid in affected_slab_ids if sid in solution['slab_delivery_start_times']]
        recalculate_delivery_times(solution, affected_slab_ids, t_curing, t_delivery)
        return solution

    return solution

def GO4_shift_delivery_earlier(solution, current_day, t_curing, t_delivery):
    """
    Shifts the delivery start time of one randomly selected slab earlier.
    """
    slab_ids = list(solution['slab_delivery_start_times'].keys())
    if not slab_ids:
        return solution

    slab_id = random.choice(slab_ids)
    production_finish_time = solution['slab_production_finish_times'].get(slab_id, current_day)
    current_delivery_time = solution['slab_delivery_start_times'][slab_id]

    max_shift_days = max(1, current_delivery_time - (production_finish_time + t_curing))
    shift_days = random.randint(1, min(int(max_shift_days), 3))

    new_delivery_time = max(current_delivery_time - shift_days, production_finish_time + t_curing)
    solution['slab_delivery_start_times'][slab_id] = new_delivery_time
    solution['slab_delivery_arrival_times'][slab_id] = new_delivery_time + t_delivery

    return solution

def GO5_shift_delivery_later(solution, t_delivery):
    """
    Shifts the delivery start time of one randomly selected slab later.
    """
    slab_ids = list(solution['slab_delivery_start_times'].keys())
    if not slab_ids:
        return solution

    slab_id = random.choice(slab_ids)
    current_delivery_time = solution['slab_delivery_start_times'][slab_id]
    shift_amount = random.choice([1, 2])

    new_delivery_time = current_delivery_time + shift_amount
    solution['slab_delivery_start_times'][slab_id] = new_delivery_time
    solution['slab_delivery_arrival_times'][slab_id] = new_delivery_time + t_delivery

    return solution

def GO6_shift_subsequent_batches(solution, slab_dimensions, t_slab, t_setup, current_day, t_curing, t_delivery, direction=None):
    """
    Shifts the production start time of a randomly selected batch and all subsequent batches
    either earlier or later by the same amount as a single block.
    - For "earlier" direction, calculates the earliest feasible start time based on the previous batch's finish time + setup.
    - For "later" direction, calculates the latest feasible start time based on the next batch's start time - setup - t_slab.
    - Maintains relative positions of subsequent batches by shifting them together.
    - Updates delivery times for affected slabs.
    - Returns the modified solution or the original if no shift is possible.

    Args:
        solution: The current solution dictionary.
        slab_dimensions: Dict of {slab_id: (length, width, height)}.
        t_slab: Production time for a slab.
        t_setup: Base setup time between slabs.
        current_day: Current day for scheduling.
        t_curing: Curing time before delivery.
        t_delivery: Delivery duration.
        direction: String, either "earlier" or "later". If None, chosen randomly.
    """
    # Select a table with at least one batch
    table_name = random.choice([t for t in solution['table_assignments'] if solution['table_assignments'][t]])
    batch_list = solution['table_assignments'][table_name]
    if not batch_list:
        return solution

    # Randomly choose direction if not specified
    if direction is None:
        direction = random.choice(["earlier", "later"])

    tried_indices = set()
    num_batches = len(batch_list)

    while len(tried_indices) < num_batches:
        # Select a random batch that hasn't been tried yet
        remaining_indices = [idx for idx in range(num_batches) if idx not in tried_indices]
        batch_idx = random.choice(remaining_indices)
        tried_indices.add(batch_idx)

        batch = batch_list[batch_idx]
        if not batch:
            continue

        # Use the first slab in the batch as a representative
        slab_id = batch[0]
        if slab_id not in solution['slab_production_start_times']:
            print(f"Warning: Slab {slab_id} in table {table_name} missing production start time.")
            continue
        if slab_id not in solution['slab_production_finish_times']:
            print(f"Warning: Slab {slab_id} in table {table_name} missing production finish time.")
            continue

        current_start_time = solution['slab_production_start_times'][slab_id]
        current_finish_time = solution['slab_production_finish_times'][slab_id]

        # Calculate the bound based on direction
        if direction == "earlier":
            # Earliest bound: Can't start before previous batch's finish time + setup
            if batch_idx == 0:
                earliest_bound = current_day + 1
            else:
                prev_batch = batch_list[batch_idx - 1]
                if not prev_batch:
                    continue
                prev_slab_id = prev_batch[0]
                if prev_slab_id not in solution['slab_production_finish_times']:
                    print(f"Warning: Previous batch slab {prev_slab_id} in table {table_name} missing finish time.")
                    continue
                if prev_slab_id not in slab_dimensions or slab_id not in slab_dimensions:
                    print(f"Warning: Missing dimensions for slab {prev_slab_id} or {slab_id} in table {table_name}. Skipping.")
                    continue
                try:
                    l1, w1, h1 = slab_dimensions[prev_slab_id]
                    l2, w2, h2 = slab_dimensions[slab_id]
                    if None in (l1, w1, h1, l2, w2, h2):
                        print(f"Warning: Invalid dimensions for slab {prev_slab_id} or {slab_id}: {slab_dimensions.get(prev_slab_id)} or {slab_dimensions.get(slab_id)}. Skipping.")
                        continue
                    diff_factor = slab_setup_diff_for_time(w1, h1, w2, h2)
                    setup_time = diff_factor * t_setup
                    prev_finish_time = solution['slab_production_finish_times'][prev_slab_id]
                    earliest_bound = prev_finish_time + setup_time
                except Exception as e:
                    print(f"Error calculating setup time for slabs {prev_slab_id} and {slab_id}: {e}. Skipping.")
                    continue
            new_start_time = shift_amount_earlier(current_start_time, earliest_bound)

        else:  # direction == "later"
            # Latest bound: Can't overlap with the next batch's start time
            is_last_batch = (batch_idx + 1 >= len(batch_list))
            next_start_time = float('inf') if is_last_batch else solution['slab_production_start_times'].get(batch_list[batch_idx + 1][0], float('inf'))
            next_slab_id = batch_list[batch_idx + 1][0] if batch_idx + 1 < len(batch_list) else None

            if is_last_batch or next_start_time == float('inf'):
                latest_bound = current_start_time + 5  # Arbitrary 5-day limit for last batch
            else:
                if slab_id is None or next_slab_id is None or slab_id not in slab_dimensions or next_slab_id not in slab_dimensions:
                    print(f"Warning: Missing dimensions for slab {slab_id} or {next_slab_id} in table {table_name}. Using fallback latest_bound.")
                    latest_bound = current_start_time + 5
                else:
                    l1, w1, h1 = slab_dimensions[slab_id]
                    l2, w2, h2 = slab_dimensions[next_slab_id]
                    if None in (l1, w1, h1, l2, w2, h2):
                        print(f"Warning: Invalid dimensions for slab {slab_id} or {next_slab_id}: {slab_dimensions.get(slab_id)} or {slab_dimensions.get(next_slab_id)}. Using fallback latest_bound.")
                        latest_bound = current_start_time + 5
                    else:
                        diff_factor = slab_setup_diff_for_time(w1, h1, l2, h2)  # Note: Using l2 instead of w2 for consistency with setup diff
                        setup_time = diff_factor * t_setup
                        # Constraint: (new_start_time + t_slab) + setup_time <= next_start_time
                        # So: new_start_time <= next_start_time - setup_time - t_slab
                        latest_bound = next_start_time - setup_time - t_slab
                        latest_bound = max(current_start_time, min(latest_bound, current_start_time + 5))  # Cap at 5 days
            new_start_time = shift_amount_later(current_start_time, latest_bound)

        if new_start_time == current_start_time:
            continue

        # Apply the shift to the selected batch and all subsequent batches as a single block
        shift_amount = new_start_time - current_start_time if direction == "later" else current_start_time - new_start_time
        affected_slab_ids = []
        can_shift = True
        original_times = {
            'slab_production_start_times': copy.deepcopy(solution['slab_production_start_times']),
            'slab_production_finish_times': copy.deepcopy(solution['slab_production_finish_times']),
            'slab_delivery_start_times': copy.deepcopy(solution['slab_delivery_start_times']),
            'slab_delivery_arrival_times': copy.deepcopy(solution['slab_delivery_arrival_times'])
        }

        for idx in range(batch_idx, len(batch_list)):
            curr_batch = batch_list[idx]
            for slab_id in curr_batch:
                if slab_id not in solution['slab_production_start_times']:
                    print(f"Warning: Slab {slab_id} in table {table_name} missing production start time.")
                    can_shift = False
                    break
                if slab_id not in solution['slab_production_finish_times']:
                    print(f"Warning: Slab {slab_id} in table {table_name} missing production finish time.")
                    can_shift = False
                    break

                # Apply the shift (earlier: subtract, later: add)
                current_start = solution['slab_production_start_times'][slab_id]
                if direction == "earlier":
                    new_start = current_start - shift_amount
                else:
                    new_start = current_start + shift_amount
                solution['slab_production_start_times'][slab_id] = new_start
                solution['slab_production_finish_times'][slab_id] = new_start + t_slab

                # Shift delivery times by the same amount
                if slab_id in solution['slab_delivery_start_times']:
                    current_delivery_start = solution['slab_delivery_start_times'][slab_id]
                    if direction == "earlier":
                        new_delivery_start = current_delivery_start - shift_amount
                    else:
                        new_delivery_start = current_delivery_start + shift_amount
                    solution['slab_delivery_start_times'][slab_id] = new_delivery_start
                    solution['slab_delivery_arrival_times'][slab_id] = new_delivery_start + t_delivery

                affected_slab_ids.append(slab_id)

            if not can_shift:
                break

        if not can_shift:
            # Roll back to original times if the shift causes infeasibility
            solution['slab_production_start_times'] = original_times['slab_production_start_times']
            solution['slab_production_finish_times'] = original_times['slab_production_finish_times']
            solution['slab_delivery_start_times'] = original_times['slab_delivery_start_times']
            solution['slab_delivery_arrival_times'] = original_times['slab_delivery_arrival_times']
            continue

        # Recalculate delivery times to enforce production-delivery constraints
        affected_slab_ids = [sid for sid in affected_slab_ids if sid in solution['slab_delivery_start_times']]
        recalculate_delivery_times(solution, affected_slab_ids, t_curing, t_delivery)
        return solution

    return solution

def check_slab_solution_feasibility(solution, slab_dimensions, t_slab, t_setup, current_day, t_curing, t_delivery, go_applied=None):
    """
    Checks the feasibility of a slab solution based on production and delivery constraints.
    Returns (is_feasible: bool, error_messages: list).
    """
    is_feasible = True
    error_messages = []

    for table_name, batch_list in solution['table_assignments'].items():
        if not batch_list:
            continue

        # Check first batch
        first_batch = batch_list[0]
        if not first_batch:
            continue
        first_slab_id = first_batch[0]
        if first_slab_id not in solution['slab_production_start_times']:
            is_feasible = False
            error = f"Table {table_name}, Batch 0, Slab {first_slab_id}: Missing production start time."
            error_messages.append(error)
            continue

        first_start_time = solution['slab_production_start_times'][first_slab_id]
        if first_start_time < current_day + 1:
            is_feasible = False
            error = f"Table {table_name}, Batch 0, Slab {first_slab_id}: Start time {first_start_time} < current_day + 1 ({current_day + 1})."
            error_messages.append(error)

        # Check subsequent batches
        for i in range(1, len(batch_list)):
            curr_batch = batch_list[i]
            if not curr_batch:
                continue
            curr_slab_id = curr_batch[0]
            prev_batch = batch_list[i - 1]
            if not prev_batch:
                continue
            prev_slab_id = prev_batch[0]

            if (prev_slab_id not in solution['slab_production_finish_times'] or
                curr_slab_id not in solution['slab_production_start_times'] or
                prev_slab_id not in slab_dimensions or
                curr_slab_id not in slab_dimensions):
                is_feasible = False
                error = f"Table {table_name}, Batch {i}, Slab {curr_slab_id}: Missing production or dimension data."
                error_messages.append(error)
                continue

            prev_finish_time = solution['slab_production_finish_times'][prev_slab_id]
            curr_start_time = solution['slab_production_start_times'][curr_slab_id]

            l1, w1, h1 = slab_dimensions[prev_slab_id]
            l2, w2, h2 = slab_dimensions[curr_slab_id]
            diff_factor = slab_setup_diff_for_time(w1, h1, w2, h2)
            required_start = prev_finish_time + diff_factor * t_setup

            if curr_start_time < required_start:
                is_feasible = False
                error = f"Table {table_name}, Batch {i}, Slab {curr_slab_id}: Start time {curr_start_time} < required {required_start}."
                error_messages.append(error)

    # Check delivery times
    for table_name, batch_list in solution['table_assignments'].items():
        for batch in batch_list:
            for slab_id in batch:
                if (slab_id not in solution['slab_production_finish_times'] or
                    slab_id not in solution['slab_delivery_start_times']):
                    is_feasible = False
                    error = f"Slab {slab_id}: Missing production finish or delivery start time."
                    error_messages.append(error)
                    continue

                production_finish = solution['slab_production_finish_times'][slab_id]
                delivery_start = solution['slab_delivery_start_times'][slab_id]
                required_delivery_start = production_finish + t_curing

                if delivery_start < required_delivery_start:
                    is_feasible = False
                    error = f"Slab {slab_id}: Delivery start {delivery_start} < required {required_delivery_start}."
                    error_messages.append(error)

    if go_applied and error_messages:
        error_messages.insert(0, f"Genetic Operator Applied: {go_applied}")

    return is_feasible, error_messages

def run_slab_ga(
    slab_production_data,
    slab_delivery_WFP,
    slab_delivery_producing,
    slab_delivery_factory_inventory,
    slab_delivering,
    slab_onsite_WFE,
    slab_dimensions,
    slab_erection_date,
    parameters,
    max_generations=50,
    population_size=10,
    selection_rate=0.5,
    mutation_rate=0.3,
    operator_probabilities=None,
    current_day=0
):
    # early‑stop setup
    patience = 200
    no_improve = 0
    prev_generation_best_cost = float('inf')

    # determine how many GOs to apply per child, based on problem size
    problem_size = (
        len(slab_production_data)
        + len(slab_delivery_WFP)
        + len(slab_delivery_producing)
        + len(slab_delivery_factory_inventory)
        + len(slab_delivering)
        + len(slab_onsite_WFE)
    )
    initial_num_ops = max(1, problem_size // 20)
    num_operators_to_apply = initial_num_ops

    # STEP 1: Create Initial Population
    initial_population = slab_create_initial_population_with_start_times(
        slab_production_data=slab_production_data,
        slab_delivery_WFP=slab_delivery_WFP,
        slab_delivery_producing=slab_delivery_producing,
        slab_delivery_factory_inventory=slab_delivery_factory_inventory,
        slab_dimensions=slab_dimensions,
        slab_erection_date=slab_erection_date,
        num_slab_tables=parameters["num_slab_tables"],
        max_production_length=parameters["max_production_length"],
        length_delta_to_meet_strength_requirement=parameters["length_delta_to_meet_strength_requirement"],
        num_initial_population=population_size,
        t_slab=parameters["t_slab"],
        t_setup=parameters["t_setup"],
        t_delivery=parameters["t_delivery"],
        t_curing=parameters["t_curing"],
        current_day=current_day
    )
    current_population = initial_population

    # TRACK GLOBAL BEST
    best_sol_name_global = None
    best_sol_data_global = None
    best_costs_global = None
    best_sol_cost_global = float('inf')
    generation_best_costs = []
    generation_best_cost_components = []

    for generation in range(1, max_generations + 1):
        # STEP 2: Evaluate Fitness
        cost_results = compute_slab_objective_cost(
            current_population,
            slab_dimensions,
            slab_erection_date,
            slab_delivery_WFP,
            slab_delivery_producing,
            slab_delivery_factory_inventory,
            slab_delivering,
            slab_onsite_WFE,
            parameters,
            (
                {n: d['slab_production_start_times'] for n, d in current_population.items()},
                {n: d['slab_production_finish_times']       for n, d in current_population.items()},
                {n: d['slab_delivery_start_times']     for n, d in current_population.items()},
                {n: d['slab_delivery_arrival_times']   for n, d in current_population.items()}
            )
        )

        pop_with_costs = []
        for sol_name, sol_data in current_population.items():
            cost_dict = cost_results[sol_name]
            total_cost = cost_dict['total_cost']
            pop_with_costs.append((sol_name, sol_data, total_cost, cost_dict))
            if total_cost < best_sol_cost_global:
                best_sol_cost_global = total_cost
                best_sol_name_global = sol_name
                best_sol_data_global = copy.deepcopy(sol_data)
                best_costs_global = cost_dict

        # sort by ascending cost
        pop_with_costs.sort(key=lambda x: x[2])
        _, _, generation_best_cost, generation_best_cost_dict = pop_with_costs[0]
        generation_best_costs.append(generation_best_cost)
        generation_best_cost_components.append(generation_best_cost_dict)

        print(f"Generation {generation}: best cost = {generation_best_cost:.2f}")

        # early‑stop
        if generation_best_cost < prev_generation_best_cost:
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"No improvement in {patience} generations. Stopping.")
                break
        prev_generation_best_cost = generation_best_cost

        # every 100th generation, reduce operator budget by 1 (min 1)
        if generation % 100 == 0:
            num_operators_to_apply = max(1, num_operators_to_apply - 1)
            print(f"[Gen {generation}] num_operators_to_apply -> {num_operators_to_apply}")

        # STEP 3: Selection
        num_to_keep = max(1, int(len(pop_with_costs) * selection_rate))
        survivors = pop_with_costs[:num_to_keep]

        next_population = {
            f"survivor_{generation}_{i}": copy.deepcopy(sol_data)
            for i, (_, sol_data, _, _) in enumerate(survivors)
        }

        # STEP 4: Reproduction / Mutation with multiple GOs
        while len(next_population) < population_size:
            _, parent_data, _, _ = random.choice(survivors)
            child_data = copy.deepcopy(parent_data)
            if random.random() < mutation_rate:
                for _ in range(num_operators_to_apply):
                    r = random.random()
                    cum = 0.0
                    probs = operator_probabilities or {
                        "GO1": 0.2, "GO2": 0.2, "GO3": 0.2,
                        "GO4": 0.2, "GO5": 0.1, "GO6": 0.1
                    }
                    for op_name, op_prob in probs.items():
                        cum += op_prob
                        if r <= cum:
                            if op_name == "GO1":
                                child_data = GO1_batch_manipulation(
                                    child_data, slab_dimensions,
                                    parameters["t_slab"], parameters["t_setup"],
                                    current_day, parameters["t_curing"], parameters["t_delivery"]
                                )
                            elif op_name == "GO2":
                                child_data = GO2_shift_batch_production_earlier(
                                    child_data, slab_dimensions,
                                    parameters["t_slab"], parameters["t_setup"],
                                    current_day, parameters["t_curing"], parameters["t_delivery"]
                                )
                            elif op_name == "GO3":
                                child_data = GO3_shift_batch_production_later(
                                    child_data, slab_dimensions,
                                    parameters["t_slab"], parameters["t_setup"],
                                    parameters["t_curing"], parameters["t_delivery"]
                                )
                            elif op_name == "GO4":
                                child_data = GO4_shift_delivery_earlier(
                                    child_data, current_day,
                                    parameters["t_curing"], parameters["t_delivery"]
                                )
                            elif op_name == "GO5":
                                child_data = GO5_shift_delivery_later(
                                    child_data, parameters["t_delivery"]
                                )
                            elif op_name == "GO6":
                                child_data = GO6_shift_subsequent_batches(
                                    child_data, slab_dimensions,
                                    parameters["t_slab"], parameters["t_setup"],
                                    current_day, parameters["t_curing"], parameters["t_delivery"]
                                )
                            break
            new_name = f"child_{generation}_{len(next_population)}"
            next_population[new_name] = child_data

        current_population = next_population

    print("\nBest cost per generation:")
    for i, cost in enumerate(generation_best_costs, 1):
        print(f"  Gen {i}: {cost:.2f}")

    print(f"\nGA complete. Best solution: {best_sol_name_global}, cost = {best_sol_cost_global:.2f}")
    return (
        best_sol_name_global,
        best_sol_data_global,
        best_sol_cost_global,
        best_costs_global,
        generation_best_costs,
        generation_best_cost_components
    )

def plot_cost_vs_generation(gen_costs, gen_cost_components):
    """
    Plots each cost component separately in individual figures, plus total cost on its own.
    
    Args:
        gen_costs (list[float]): Best total costs per generation.
        gen_cost_components (list[dict]): List of dicts like 
            [
              {
                "setup_cost": X, 
                "factory_inventory_cost": Y,
                "onsite_inventory_cost": Z,
                "late_delivery_penalty": P,
                "transportation_cost": Q
              },
              ...
            ]
    """
    if not gen_costs or not gen_cost_components:
        print("No generation costs to plot.")
        return
    
    # Create generation numbers
    generations = list(range(1, len(gen_costs) + 1))
    
    # Extract individual cost components into lists
    setup_costs = [cdict['setup_cost'] for cdict in gen_cost_components]
    factory_inventory_costs = [cdict['factory_inventory_cost'] for cdict in gen_cost_components]
    onsite_inventory_costs = [cdict['onsite_inventory_cost'] for cdict in gen_cost_components]
    late_penalty_costs = [cdict['late_delivery_penalty'] for cdict in gen_cost_components]
    transportation_costs = [cdict['transportation_cost'] for cdict in gen_cost_components]
    
    # 1) Plot Total Cost in a single figure
    plt.figure()
    plt.plot(generations, gen_costs, marker='o', linestyle='-', color='black', linewidth=2)
    plt.title("Total Cost vs Generation (Slabs)")
    plt.xlabel("Generation")
    plt.ylabel("Cost")
    plt.grid(True)
    plt.show()
    
    # 2) Setup Cost
    plt.figure()
    plt.plot(generations, setup_costs, marker='o', linestyle='--', color='blue')
    plt.title("Setup Cost vs Generation (Slabs)")
    plt.xlabel("Generation")
    plt.ylabel("Cost")
    plt.grid(True)
    plt.show()
    
    # 3) Factory Inventory Cost
    plt.figure()
    plt.plot(generations, factory_inventory_costs, marker='o', linestyle='--', color='green')
    plt.title("Factory Inventory Cost vs Generation (Slabs)")
    plt.xlabel("Generation")
    plt.ylabel("Cost")
    plt.grid(True)
    plt.show()
    
    # 4) Onsite Inventory Cost
    plt.figure()
    plt.plot(generations, onsite_inventory_costs, marker='o', linestyle='--', color='red')
    plt.title("Onsite Inventory Cost vs Generation (Slabs)")
    plt.xlabel("Generation")
    plt.ylabel("Cost")
    plt.grid(True)
    plt.show()
    
    # 5) Late Delivery Penalty
    plt.figure()
    plt.plot(generations, late_penalty_costs, marker='o', linestyle='--', color='purple')
    plt.title("Late Delivery Penalty vs Generation (Slabs)")
    plt.xlabel("Generation")
    plt.ylabel("Cost")
    plt.grid(True)
    plt.show()
    
    # 6) Transportation Cost
    plt.figure()
    plt.plot(generations, transportation_costs, marker='o', linestyle='--', color='orange')
    plt.title("Transportation Cost vs Generation (Slabs)")
    plt.xlabel("Generation")
    plt.ylabel("Cost")
    plt.grid(True)
    plt.show()

def plot_inventory_vs_days(best_sol_data, slab_erection_date, slab_delivery_producing, slab_delivery_factory_inventory, slab_delivering, slab_onsite_WFE, t_slab, t_curing, t_delivery, current_day):
    """
    Plots factory and onsite inventory levels over days for the best slab solution.
    """
    factory_inv = slab_count_factory_inventory_daily(
        best_sol_data['slab_production_finish_times'],
        best_sol_data['slab_delivery_start_times'],
        slab_delivery_producing,
        slab_delivery_factory_inventory,
        t_slab,
        t_curing,
        current_day
    )
    onsite_inv = slab_count_onsite_inventory_daily(
        best_sol_data['slab_delivery_arrival_times'],
        slab_erection_date,
        slab_delivering,
        slab_onsite_WFE,
        t_delivery,
        current_day
    )

    days = sorted(set(list(factory_inv.keys()) + list(onsite_inv.keys())))
    factory_levels = [factory_inv.get(day, 0) for day in days]
    onsite_levels = [onsite_inv.get(day, 0) for day in days]

    plt.figure(figsize=(10, 6))
    plt.plot(days, factory_levels, 'b-o', label='Factory Inventory')
    plt.plot(days, onsite_levels, 'r-o', label='Onsite Inventory')
    plt.title("Factory & Onsite Inventory vs. Days (Best Slab Solution)")
    plt.xlabel("Day")
    plt.ylabel("Inventory Level")
    plt.legend()
    plt.grid(True)
    plt.show()

def read_production_data(file_path, sheet_name, dimension_map, max_install_day):
    """
    Reads slab production data from Excel, filtering by factory_type 'H'
    and install_day <= max_install_day.
    """
    df = pd.read_excel(file_path, sheet_name=sheet_name)
    print("Columns in DataFrame:", df.columns.tolist())
    
    # Filter for factory_type = 'H' and install_day <= max_install_day
    df = df[(df['factory_type'] == 'H') & (df['install_day'] <= max_install_day)]
    
    if df.empty:
        print(f"No slabs found with factory_type = 'H' and install_day <= {max_install_day}.")
        return []
    
    # Ensure required columns exist
    required_columns = ['element_id', 'install_day', 'current_status', 'production_group', 'sequence_id']
    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"Column '{col}' not found in the Excel sheet.")
    
    data = []
    for _, row in df.iterrows():
        prod_group = row['production_group']
        if 'H' not in dimension_map or prod_group not in dimension_map['H']:
            print(f"Warning: No dimension mapping for factory_type 'H' and production_group {prod_group} "
                  f"for element_id {row['element_id']}. Skipping.")
            continue
        
        dims = dimension_map['H'][prod_group]
        data.append({
            'id':            row['element_id'],
            'length':        dims['length'],
            'width':         dims['width'],
            'height':        dims['height'],
            'install_day':   row['install_day'],
            'current_status':row['current_status'],
            'sequence_id':   row['sequence_id']
        })
    
    print(f"Processed {len(data)} slab records (install_day <= {max_install_day}).")
    return data

def readCurrentDayInformation(filepath: str = "/Users/jiyuan/Desktop/slab_current_day_info.xlsx"
                            ) -> Tuple[int, Dict[str, Tuple[float, float, float]]]:
    """
    Reads the current day information from the Excel sheet and returns:
      - current_day: the integer value from the 'current_day' column
      - table_current_dimension: a dict mapping each table name to its (Length, Width, Height) tuple
    
    Raises:
        ValueError: If current_day cannot be converted to integer or is missing
    """
    df = pd.read_excel(filepath)
    
    # Extract and validate current_day
    try:
        current_day = int(df['current_day'].dropna().iloc[0])
    except (IndexError, ValueError) as e:
        raise ValueError("Could not read valid integer current_day from the Excel file") from e
    
    # Build the dimension dictionary
    dims_df = df[['Table', 'Length', 'Width', 'Height']].dropna(subset=['Table'])
    table_current_dimension = {
        row['Table']: (row['Length'], row['Width'], row['Height'])
        for _, row in dims_df.iterrows()
    }
    
    return current_day, table_current_dimension

def update_slab_current_day_info(best_sol_data, current_day_file, slab_dimensions, num_slab_tables=6):
    """
    Update slab current day info based on production finish times
    
    Args:
        best_sol_data: Dictionary containing GA solution data
        current_day_file: Path to current day info Excel file
        slab_dimensions: Dict mapping element_id to (length, width, height)
        num_slab_tables: Number of slab tables (default 6)
    """
    # Load current day info file
    current_day_info = pd.read_excel(current_day_file)
    
    # Get current day (cell A2) and calculate target day
    current_day = current_day_info.iloc[0, 0]
    new_current_day = current_day + 1
    target_day = new_current_day + 3
    
    # Store original dimensions
    original_dims = {
        f"table_{i}": {
            'Length': current_day_info.iloc[i, 2],
            'Width': current_day_info.iloc[i, 3],
            'Height': current_day_info.iloc[i, 4]
        } for i in range(1, num_slab_tables + 1)
    }
    
    # Prepare table update data
    table_updates = {f"table_{i}": None for i in range(1, num_slab_tables + 1)}
    
    # Process each table assignment - handle nested batches
    for table_name, batches in best_sol_data['table_assignments'].items():
        elements = []
        for batch in batches:  # Each batch is a list of element IDs
            for eid in batch:  # Process each element in the batch
                finish_time = best_sol_data['slab_production_finish_times'].get(eid)
                dimensions = slab_dimensions.get(eid, (None, None, None))
                elements.append({
                    'element_id': eid,
                    'finish_time': finish_time,
                    'dimensions': dimensions
                })
        
        # Step 1: Check for exact matches (finish_time == target_day)
        exact_matches = [e for e in elements if e['finish_time'] == target_day]
        if exact_matches:
            table_updates[table_name] = exact_matches[0]['dimensions']
            continue
            
        # Step 2: Find closest future finish time > target_day
        future_items = [e for e in elements if e['finish_time'] and e['finish_time'] > target_day]
        if future_items:
            closest_item = min(future_items, key=lambda x: x['finish_time'])
            table_updates[table_name] = closest_item['dimensions']
    
    # Apply updates to current_day_info
    for i in range(1, num_slab_tables + 1):
        table_name = f"table_{i}"
        table_row = current_day_info[current_day_info['Table'] == table_name].index[0]
        
        if table_updates[table_name]:
            # Update with new dimensions
            current_day_info.at[table_row, 'Length'] = table_updates[table_name][0]
            current_day_info.at[table_row, 'Width'] = table_updates[table_name][1]
            current_day_info.at[table_row, 'Height'] = table_updates[table_name][2]
        else:
            # Keep original dimensions
            current_day_info.at[table_row, 'Length'] = original_dims[table_name]['Length']
            current_day_info.at[table_row, 'Width'] = original_dims[table_name]['Width']
            current_day_info.at[table_row, 'Height'] = original_dims[table_name]['Height']
    
    # Update current day
    current_day_info.iloc[0, 0] = new_current_day
    
    # Save the updated file
    current_day_info.to_excel(current_day_file, index=False)
    print(f"Updated current day to {new_current_day}. Target day was {target_day}")

def process_solution(args):
    """
    Process a single solution (group of slabs with the same sequence_id).
    
    Args:
        args: Tuple containing (sequence_id, solution_data, dimension_map, parameters, output_folder, operator_probabilities).
        
    Returns:
        Tuple of (sequence_id, DataFrame, time_taken) or (sequence_id, None, 0) if an error occurs.
    """
    sequence_id, solution_data, dimension_map, parameters, output_folder, operator_probabilities = args
    
    # Categorize slabs based on current_status
    slab_production_data = [w for w in solution_data if w['current_status'] == "Waiting for production"]
    slab_delivery_WFP = [w for w in solution_data if w['current_status'] == "Waiting for production"]
    slab_delivery_producing = [w for w in solution_data if w['current_status'] == "Producing"]
    slab_delivery_factory_inventory = [w for w in solution_data if w['current_status'] == "Factory Inventory"]
    slab_delivering = [w for w in solution_data if w['current_status'] == "Delivering"]
    slab_onsite_WFE = [w for w in solution_data if w['current_status'] == "Slab waiting for erection"]

    # Extract slab dimensions and erection dates
    slab_dimensions = {w['id']: (w['length'], w['width'], w['height']) for w in solution_data}

    # Combine erection dates into a single dictionary
    slab_erection_date = {w['id']: w['install_day'] for w in solution_data if w['id'] and not pd.isna(w['id'])}

    # Run the GA algorithm
    start_time = time.time()
    best_sol_name, best_sol_data, best_sol_cost, best_costs, gen_costs, gen_cost_components = run_slab_ga(
        slab_production_data=slab_production_data,
        slab_delivery_WFP=slab_delivery_WFP,
        slab_delivery_producing=slab_delivery_producing,
        slab_delivery_factory_inventory=slab_delivery_factory_inventory,
        slab_delivering=slab_delivering,
        slab_onsite_WFE=slab_onsite_WFE,
        slab_dimensions=slab_dimensions,
        slab_erection_date=slab_erection_date,
        parameters=parameters,
        max_generations=10000,
        population_size=200,
        selection_rate=0.3,
        mutation_rate=1,
        operator_probabilities=operator_probabilities,
        current_day=parameters["current_day"]
    )
    end_time = time.time()
    time_taken = end_time - start_time

    print(f"Sequence ID: {sequence_id}")
    print(f"Best Solution: {best_sol_name}")
    print(f"Best Solution Cost: {best_sol_cost:.2f}")
    print(f"Time taken: {time_taken:.2f} seconds")

    # Assign categories to each piece (using current_status)
    category_map = {w['id']: w['current_status'] for w in solution_data}

    # Collect all piece IDs
    all_piece_ids = set()
    all_piece_ids.update(best_sol_data["slab_production_start_times"].keys())
    all_piece_ids.update(best_sol_data["slab_production_finish_times"].keys())
    all_piece_ids.update(best_sol_data["slab_delivery_start_times"].keys())
    all_piece_ids.update(best_sol_data["slab_delivery_arrival_times"].keys())
    all_piece_ids.update(slab_dimensions.keys())

    # Invert table assignments for quick lookup
    table_for_piece = {}
    for t_name, batch_list in best_sol_data["table_assignments"].items():
        for batch in batch_list:
            for pid in batch:
                table_for_piece[pid] = t_name

    # Build rows for output
    rows_list = []
    for pid in all_piece_ids:
        row_dict = {}
        
        # Category (from current_status)
        row_dict["Initial planning status"] = category_map.get(pid, "Unknown")
        
        # Piece ID
        row_dict["element_id"] = pid
        
        # Table assignment
        row_dict["Table"] = table_for_piece.get(pid, None)
        
        # Production & delivery times
        row_dict["Production_Start"] = best_sol_data["slab_production_start_times"].get(pid, None)
        row_dict["Production_Finish"] = best_sol_data["slab_production_finish_times"].get(pid, None)
        row_dict["Delivery_Start"] = best_sol_data["slab_delivery_start_times"].get(pid, None)
        row_dict["Delivery_Arrival"] = best_sol_data["slab_delivery_arrival_times"].get(pid, None)
        
        # Erection date
        row_dict["install_day"] = slab_erection_date.get(pid, None)
        
        # Dimensions
        length, width, height = slab_dimensions.get(pid, (None, None, None))
        row_dict["Length"] = length
        row_dict["Width"] = width
        row_dict["Height"] = height
        
        rows_list.append(row_dict)

    df = pd.DataFrame(rows_list)

    # Sort the DataFrame
    category_order = {
        "Waiting for production": 1,
        "Producing": 2,
        "Factory Inventory": 3,
        "Delivering": 4,
        "Slab waiting for erection": 5
    }

    df["SortOrder"] = df["Initial planning status"].map(category_order).fillna(999)
    df.sort_values(
        ["SortOrder", "Table", "Production_Start", "element_id"],
        ascending=True,
        inplace=True
    )
    df.drop(columns=["SortOrder"], inplace=True)

    # Create output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)
    output_file = os.path.join(output_folder, f"slab_output_sequence_{sequence_id}.xlsx")
    df.to_excel(output_file, index=False)
    print(f"Output saved to {output_file}")

    update_slab_current_day_info(best_sol_data, "/Users/jiyuan/Desktop/slab_current_day_info.xlsx", slab_dimensions, num_slab_tables=5)
    
    return sequence_id, df, time_taken

def main():
    # Define file path and output folder
    file_path = "/Users/jiyuan/Desktop/best_installation_schedule.xlsx"
    output_folder = "/Users/jiyuan/Desktop/slab_output_folder"

    # Define the dimension map for factory_type = 'H'
    dimension_map = {
    'H': {
        1: {'length': 4.0,  'width': 2.0, 'height': 0.4},
        2: {'length': 8.0,  'width': 2.0, 'height': 0.4},
        3: {'length': 7.0,  'width': 3.0, 'height': 0.5},
        4: {'length': 6.0,  'width': 3.0, 'height': 0.5},
        5: {'length': 9.0,  'width': 2.0, 'height': 0.4},   
        6: {'length': 8.0,  'width': 2.0, 'height': 0.5},   
        7: {'length': 7.0,  'width': 2.0, 'height': 0.4},   
        8: {'length': 5.0,  'width': 2.0, 'height': 0.4},   
        9: {'length': 11.0,  'width': 2.0, 'height': 0.4},   
        10:{'length': 9.5,  'width': 2.0, 'height': 0.4}    
    }
    }
    print("Loaded dimension map:", dimension_map)
    
    current_day, table_current_dimension = readCurrentDayInformation()
    
    # Parameters (unchanged from original slab code)
    parameters = {
        "num_slab_tables": 5,
        "t_slab": 1,
        "t_setup": 0,
        "t_curing": 2,
        "max_production_length": 25,
        "length_delta_to_meet_strength_requirement": 1.5,
        "t_delivery": 0,
        "c_setup": 130,
        "c_factory_low": 5,
        "c_factory_high": 10,
        "c_onsite_low": 5,
        "c_onsite_high": 10,
        "SI_fac": 5,
        "SI_onsite": 5,
        "c_latedelivery": 100,
        "c_transportation": 0,
        "Q_vehicle": 5,
        "current_day":          current_day + 3,
        "table_current_dimension": table_current_dimension,
        "max_install_day": current_day + 10,
    }

    operator_probabilities = {
        "GO1": 0.2,
        "GO2": 0.2,
        "GO3": 0.2,
        "GO4": 0.2,
        "GO5": 0.1,
        "GO6": 0.1
    }

    # Read all data from the single sheet
    all_slab_data = read_production_data(file_path, "best_installation_schedule", dimension_map, parameters["max_install_day"])
    print("all_slab_data:", all_slab_data)  # Debug: Inspect the data

    if not all_slab_data:
        print("No data to process.")
        return

    # Group data by sequence_id
    sequence_groups = {}
    for slab in all_slab_data:
        seq_id = slab['sequence_id']
        if seq_id not in sequence_groups:
            sequence_groups[seq_id] = []
        sequence_groups[seq_id].append(slab)

    print(f"Found {len(sequence_groups)} solutions to process.")

    # Prepare arguments for multiprocessing
    process_args = [
        (seq_id, solution_data, dimension_map, parameters, output_folder, operator_probabilities)
        for seq_id, solution_data in sequence_groups.items()
    ]

    # Use multiprocessing Pool
    total_start_time = time.time()
    with Pool(processes=os.cpu_count()) as pool:  # Use number of CPU cores
        results = pool.map(process_solution, process_args)

    total_end_time = time.time()
    total_time = total_end_time - total_start_time

    # Summarize results
    successful = sum(1 for seq_id, df, _ in results if df is not None)
    print(f"\nProcessed {len(sequence_groups)} solutions:")
    print(f"Successful: {successful}")
    print(f"Failed: {len(sequence_groups) - successful}")
    print(f"Total time taken: {total_time:.2f} seconds")

if __name__ == '__main__':
    main()