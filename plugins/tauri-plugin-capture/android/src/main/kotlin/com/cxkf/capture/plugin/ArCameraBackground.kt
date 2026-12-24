package com.cxkf.capture.plugin

import android.opengl.GLES11Ext.GL_TEXTURE_EXTERNAL_OES
import android.opengl.GLES20.*
import com.google.ar.core.Coordinates2d
import com.google.ar.core.Frame
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

/** Draws ARCore's camera texture without transferring the preview to the CPU. */
internal class ArCameraBackground {
    private val corners = floatArrayOf(-1f, -1f, 1f, -1f, -1f, 1f, 1f, 1f)
    private val transformed = FloatArray(corners.size)
    private val positions = buffer().put(corners).rewind() as FloatBuffer
    private val texCoords = buffer()
    val texture: Int
    private val program: Int
    private val positionLocation: Int
    private val uvLocation: Int

    init {
        val textures = IntArray(1)
        glGenTextures(1, textures, 0)
        texture = textures[0]
        glBindTexture(GL_TEXTURE_EXTERNAL_OES, texture)
        glTexParameteri(GL_TEXTURE_EXTERNAL_OES, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_EXTERNAL_OES, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_EXTERNAL_OES, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        glTexParameteri(GL_TEXTURE_EXTERNAL_OES, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)

        val vertex = compile(GL_VERTEX_SHADER, """
            attribute vec2 position;
            attribute vec2 uv;
            varying vec2 cameraUv;
            void main() {
                gl_Position = vec4(position, 0.0, 1.0);
                cameraUv = uv;
            }
        """.trimIndent())
        val fragment = compile(GL_FRAGMENT_SHADER, """
            #extension GL_OES_EGL_image_external : require
            precision mediump float;
            uniform samplerExternalOES cameraTexture;
            varying vec2 cameraUv;
            void main() {
                gl_FragColor = texture2D(cameraTexture, cameraUv);
            }
        """.trimIndent())
        program = glCreateProgram()
        glAttachShader(program, vertex)
        glAttachShader(program, fragment)
        glLinkProgram(program)
        val status = IntArray(1)
        glGetProgramiv(program, GL_LINK_STATUS, status, 0)
        check(status[0] == GL_TRUE) { glGetProgramInfoLog(program) }
        glDeleteShader(vertex)
        glDeleteShader(fragment)
        positionLocation = glGetAttribLocation(program, "position")
        uvLocation = glGetAttribLocation(program, "uv")
        glUseProgram(program)
        glUniform1i(glGetUniformLocation(program, "cameraTexture"), 0)
    }

    fun draw(frame: Frame) {
        frame.transformCoordinates2d(
            Coordinates2d.OPENGL_NORMALIZED_DEVICE_COORDINATES,
            corners, Coordinates2d.TEXTURE_NORMALIZED, transformed,
        )
        texCoords.position(0)
        texCoords.put(transformed)
        texCoords.position(0)
        glUseProgram(program)
        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_EXTERNAL_OES, texture)
        glVertexAttribPointer(positionLocation, 2, GL_FLOAT, false, 0, positions)
        glVertexAttribPointer(uvLocation, 2, GL_FLOAT, false, 0, texCoords)
        glEnableVertexAttribArray(positionLocation)
        glEnableVertexAttribArray(uvLocation)
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4)
        glDisableVertexAttribArray(positionLocation)
        glDisableVertexAttribArray(uvLocation)
    }

    private fun buffer(): FloatBuffer =
        ByteBuffer.allocateDirect(corners.size * Float.SIZE_BYTES)
            .order(ByteOrder.nativeOrder()).asFloatBuffer()

    private fun compile(type: Int, source: String): Int {
        val shader = glCreateShader(type)
        glShaderSource(shader, source)
        glCompileShader(shader)
        val status = IntArray(1)
        glGetShaderiv(shader, GL_COMPILE_STATUS, status, 0)
        check(status[0] == GL_TRUE) { glGetShaderInfoLog(shader) }
        return shader
    }
}
