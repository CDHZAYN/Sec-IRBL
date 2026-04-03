from util.run_std import run_std
from controller.agentless import main as agentless_main
from controller.auto_code_rover import main as acr_main

localizer_name_to_controller_dict = {
    'agentless': agentless_main,
    'auto-code-rover': acr_main,
}


def main():
    localizer_name_list = ['agentless']
    project_filename_list = run_std()
            
    print("Processed project filename list:", project_filename_list)

    for i, input_json_filename in enumerate(project_filename_list):
        print(f'processing {i + 1}/{len(project_filename_list)}', input_json_filename)

        for localizer_name in localizer_name_list:
            localizer_name_to_controller_dict[localizer_name](input_json_filename)

if __name__ == '__main__':
    main()
