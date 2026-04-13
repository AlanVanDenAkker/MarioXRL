from No_feedback_mountaincar import run_no_feedback
from student_mountaincar import run_student
from random_student_mountaincar import run_random_student

if __name__ == '__main__':
    for i in range(1, 101):
        print('Step #', i)

        (test_means_no_feedback, test_std_no_feedback, test_LB_no_feedback, test_UB_no_feedback, env_solved_step_no_feedback, auc_no_feedback) = run_no_feedback()
        print(f"""
no_feedback_means{i} = {test_means_no_feedback}
test_std_no_feedback{i} = {test_std_no_feedback}
no_feedback_LB{i} = {test_LB_no_feedback}
no_feedback_UB{i} = {test_UB_no_feedback}
no_feedback_env_solved_step{i} = {env_solved_step_no_feedback}
no_feedback_auc{i} = {auc_no_feedback}
                """)

        (test_means_student, test_std_student, test_LB_student, test_UB_student, env_solved_step_student, auc_student) = run_student()
        print(f"""
student_means{i} = {test_means_student}
test_std_student{i} = {test_std_student}
student_LB{i} = {test_LB_student}
student_UB{i} = {test_UB_student}
student_env_solved_step{i} = {env_solved_step_student}
student_auc{i} = {auc_student}
                """)

        (test_means_random_student, test_std_random_student, test_LB_random_student, test_UB_random_student, env_solved_step_random_student, auc_random_student) = run_random_student()
        print(f"""
random_student_means{i} = {test_means_random_student}
test_std_random_student{i} = {test_std_random_student}
random_student_LB{i} = {test_LB_random_student}
random_student_UB{i} = {test_UB_random_student}
random_student_env_solved_step{i} = {env_solved_step_random_student}
random_student_auc{i} = {auc_random_student}
            """)