import jetbrains.buildServer.configs.kotlin.*
import jetbrains.buildServer.configs.kotlin.buildFeatures.swabra
import jetbrains.buildServer.configs.kotlin.buildSteps.script

object PoetryTemplate : Template({
    name = "D-FAST Poetry configuration"

    artifactRules = """
        coverage.xml
        report.xml
    """.trimIndent()
    buildNumberPattern = "%build.revisions.short%"

    params {
        param("PYTHON_HOME", "C:\\python-temp")
        param("PYTHON_EXE", "C:\\python-temp\\python\\python.exe")
        // python-build-standalone release (https://github.com/astral-sh/python-build-standalone/releases)
        // that ships the exact %python.version%. Update this tag together with python.version, since each
        // release carries only the newest patch of every minor (release 20250521 ships CPython 3.11.12).
        param("PYTHON_RELEASE", "20250521")
        // SHA256 of the install_only archive, from the asset's published ".sha256" sidecar. The archive is
        // extracted and executed, so it is verified before use. Update together with PYTHON_RELEASE /
        // python.version (download "<asset>.tar.gz.sha256" from the release to get the new value).
        param("PYTHON_SHA256", "a4348fb3005065c58baabcbdbe057c5f57b286342eb040039eb3f9e9159f6e0c")
        param("POETRY_HOME", "C:\\poetry-temp")
        param("POETRY_EXE", "C:\\poetry-temp\\poetry\\bin\\poetry.exe")
    }

    vcs {
        cleanCheckout = true
    }

    steps {
        script {
            name = "Install Python"
            id = "install_python"
            scriptContent = """
                rem Self-provision a portable CPython from python-build-standalone so the build is
                rem reproducible and independent of whatever Python an agent happens to have.
                if not exist %PYTHON_HOME% mkdir %PYTHON_HOME%
                curl -fsSL --retry 3 --retry-delay 5 https://github.com/astral-sh/python-build-standalone/releases/download/%PYTHON_RELEASE%/cpython-%python.version%+%PYTHON_RELEASE%-x86_64-pc-windows-msvc-install_only.tar.gz -o %PYTHON_HOME%\python.tar.gz
                rem Verify the archive against the published SHA256 before extracting/executing it.
                certutil -hashfile %PYTHON_HOME%\python.tar.gz SHA256 | findstr /i "%PYTHON_SHA256%" >nul || (echo SHA256 verification FAILED & exit /b 1)
                echo SHA256 verified
                tar -xzf %PYTHON_HOME%\python.tar.gz -C %PYTHON_HOME%
                del %PYTHON_HOME%\python.tar.gz
                %PYTHON_EXE% --version
                rem pip >= 26.2.2 vendors the certifi that drops the compromised eMudhra roots
                %PYTHON_EXE% -m pip install --upgrade "pip>=26.2.2"
            """.trimIndent()
        }
        script {
            name = "Install Poetry standalone"
            id = "install_poetry"
            scriptContent = """
                mkdir %POETRY_HOME%
                curl -sSL https://install.python-poetry.org -o %POETRY_HOME%\install-poetry.py
                set POETRY_HOME=%POETRY_HOME%\poetry
                %PYTHON_EXE% %POETRY_HOME%\install-poetry.py --force
                del %POETRY_HOME%\install-poetry.py
            """.trimIndent()
        }
        script {
            name = "Create Poetry environment"
            id = "create_poetry_environment"
            scriptContent = """
                %POETRY_EXE% env use %PYTHON_EXE%
                %POETRY_EXE% run python --version
            """.trimIndent()
        }
        script {
            name = "Install dependencies via poetry"
            id = "Install_dependencies_via_poetry"
            scriptContent = """
                %POETRY_EXE% install
            """.trimIndent()
        }
        script {
            name = "Cleanup Poetry environment and installation"
            id = "cleanup_poetry_environment"
            executionMode = BuildStep.ExecutionMode.ALWAYS
            scriptContent = """
                %POETRY_EXE% env remove --all
                rmdir /S /Q %POETRY_HOME%
                rmdir /S /Q %PYTHON_HOME%
            """.trimIndent()
        }
    }

    requirements {
        contains("teamcity.agent.jvm.os.name", "Windows")
    }
})
