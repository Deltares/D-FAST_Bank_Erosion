import jetbrains.buildServer.configs.kotlin.*
import jetbrains.buildServer.configs.kotlin.buildSteps.script
import jetbrains.buildServer.configs.kotlin.failureConditions.BuildFailureOnText
import jetbrains.buildServer.configs.kotlin.failureConditions.failOnText

object BuildMain : BuildType({
    templates(PoetryTemplate)
    name = "Build without command window"
    description = "Build D-FAST Bank Erosion without terminal window as main distribution"

    artifactRules = """
        dfastbe.dist => dfastbe.zip
        compilation-report.xml =>.
    """.trimIndent()

    vcs {
        root(DslContext.settingsRoot)
    }

    steps {
        script {
            name = "build D-FAST BE"
            id = "build_D_FAST_BE"
            scriptContent = """
                %POETRY_EXE% run .\BuildScripts\BuildDfastbe_no_command_window.bat
            """.trimIndent()
        }
        stepsOrder = arrayListOf("install_python", "install_poetry", "create_poetry_environment", "Install_dependencies_via_poetry", "build_D_FAST_BE", "cleanup_poetry_environment")
    }

    failureConditions {
        executionTimeoutMin = 90
        failOnText {
            conditionType = BuildFailureOnText.ConditionType.CONTAINS
            pattern = "AssertionError"
            failureMessage = "AssertionError"
            reverse = false
            stopBuildOnFailure = true
        }
    }

    dependencies {
        snapshot(TestBinaries) {
            onDependencyFailure = FailureAction.FAIL_TO_START
        }

        dependency(LatexManual) {
            snapshot {
                onDependencyFailure = FailureAction.FAIL_TO_START
            }

            artifacts {
                artifactRules = "+:*.pdf => docs/"
            }
        }

    }
})